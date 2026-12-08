package io.github.mangi.eta.agent.model.provider.openai

import com.sun.net.httpserver.HttpServer
import io.github.mangi.eta.agent.runtime.AgentRunController
import java.io.OutputStream
import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import io.github.mangi.eta.agent.model.provider.AgentModelClient
import io.github.mangi.eta.agent.model.provider.AssistantBlockKind
import io.github.mangi.eta.agent.model.provider.ProviderEvent
import io.github.mangi.eta.agent.model.provider.ProviderRequest
import io.github.mangi.eta.data.model.CustomBody
import io.github.mangi.eta.data.model.CustomProviderSetting
import io.github.mangi.eta.data.model.Model
import io.github.mangi.eta.data.model.ModelReasoningCapabilities
import io.github.mangi.eta.data.model.OpenAiCompatibleProviderSetting
import io.github.mangi.eta.data.model.OpenAiEndpointMode
import io.github.mangi.eta.data.model.ProviderSourceTypes
import io.github.mangi.eta.data.model.ReasoningEffort
import io.github.mangi.eta.data.provider.ReasoningCapabilityResolver
import io.github.mangi.eta.data.repository.RuntimeConfigRepository
import io.github.mangi.eta.data.repository.catalog.RemoteModelFetcher
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive

class OpenAiChatCompletionsProviderTest {
    @Test
    fun thinkingStreamsBeforeDoneAndClosesBeforeTheUsageTail() {
        val firstDelta = CountDownLatch(1)
        val textEnded = CountDownLatch(1)
        val endedBeforeTail = AtomicBoolean(false)
        withSseServer(
            body = "",
            writeBody = { output ->
                output.write(sseChunk(JSONObject().put("reasoning_content", "先分析，")).toByteArray())
                output.flush()
                check(firstDelta.await(5, TimeUnit.SECONDS))
                output.write(sseChunk(
                    JSONObject().put("reasoning_content", "再回答。").put("content", "最终答案"),
                    finishReason = "stop",
                ).toByteArray())
                output.flush()
                endedBeforeTail.set(textEnded.await(5, TimeUnit.SECONDS))
                check(endedBeforeTail.get())
                output.write((usageChunk(JSONObject().put("total_tokens", 18)) + "data: [DONE]\n\n").toByteArray())
            },
        ) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            val response = OpenAiChatCompletionsProvider.complete(providerRequest(baseUrl), AgentRunController()) { event ->
                events += event
                if (event is ProviderEvent.BlockDelta && event.kind == AssistantBlockKind.THINKING) {
                    firstDelta.countDown()
                }
                if (event is ProviderEvent.BlockEnd && event.kind == AssistantBlockKind.TEXT) {
                    textEnded.countDown()
                }
            }

            assertEquals("先分析，再回答。", response.assistantMessage.getString("reasoning_content"))
            assertTrue(endedBeforeTail.get())
            assertEquals("最终答案", response.assistantMessage.getString("content"))
            assertEquals(listOf("先分析，", "再回答。"), events.filterIsInstance<ProviderEvent.BlockDelta>()
                .filter { it.kind == AssistantBlockKind.THINKING }.map { it.delta })
            assertEquals(listOf(AssistantBlockKind.THINKING, AssistantBlockKind.TEXT),
                events.filterIsInstance<ProviderEvent.BlockEnd>().map { it.kind })
            assertEquals(18, events.filterIsInstance<ProviderEvent.Usage>().single().usage.contextTokens)
        }
    }

    @Test
    fun reasoningAliasesAndStructuredDetailsDisplayOnceWithoutOpaqueFields() {
        val body = buildString {
            append(sseChunk(JSONObject().put("reasoning_content", "第一段")
                .put("reasoning", "第一段").put("reasoning_details", JSONArray().put(
                    JSONObject().put("type", "reasoning.text").put("text", "第一段"),
                ))))
            append(sseChunk(JSONObject().put("reasoning_content", JSONObject.NULL).put("reasoning", "第二段")))
            append(sseChunk(JSONObject().put("reasoning_content", "").put("reasoning", JSONObject.NULL)
                .put("reasoning_details", JSONArray()
                    .put(JSONObject().put("type", "reasoning.text").put("text", "第三段").put("signature", "opaque-signature"))
                    .put(JSONObject().put("type", "reasoning.encrypted").put("data", "opaque-data"))
                    .put(JSONObject().put("type", "reasoning.summary").put("summary", "摘要")))))
            append(sseChunk(JSONObject().put("content", "答案"), finishReason = "stop"))
            append("data: [DONE]\n\n")
        }
        withSseServer(body) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            val response = OpenAiChatCompletionsProvider.complete(providerRequest(baseUrl), AgentRunController(), events::add)

            assertEquals("第一段第二段第三段摘要", response.assistantMessage.getString("reasoning_content"))
            assertEquals(listOf("第一段", "第二段", "第三段摘要"), events.filterIsInstance<ProviderEvent.BlockDelta>()
                .filter { it.kind == AssistantBlockKind.THINKING }.map { it.delta })
            assertEquals("第一段第二段第三段摘要", events.filterIsInstance<ProviderEvent.BlockEnd>()
                .single { it.kind == AssistantBlockKind.THINKING }.content)
        }
    }

    @Test
    fun multilineDataFramesPreserveThinkingAndText() {
        val payload = JSONObject().put("choices", JSONArray().put(JSONObject().put("delta", JSONObject()
            .put("reasoning_content", "分析\n继续").put("content", "答案")))).toString(2)
        val body = ": keepalive\r\n\r\n" +
            payload.lines().joinToString("\r\n") { "data: $it" } + "\r\n\r\ndata: [DONE]\r\n\r\n"
        withSseServer(body) { baseUrl ->
            val response = OpenAiChatCompletionsProvider.complete(providerRequest(baseUrl), AgentRunController())
            assertEquals("分析\n继续", response.assistantMessage.getString("reasoning_content"))
            assertEquals("答案", response.assistantMessage.getString("content"))
        }
    }

    @Test
    fun completeParsesTextDeltasWithDoneSentinel() {
        val body = buildString {
            append(sseChunk(JSONObject().put("content", "Hel")))
            append(sseChunk(JSONObject().put("content", "lo"), finishReason = "stop"))
            append("data: [DONE]\n\n")
        }

        withSseServer(body) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            val response = OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl),
                runController = AgentRunController(),
                onEvent = events::add
            )

            assertEquals("Hello", response.assistantMessage.getString("content"))
            assertEquals(
                "Hello",
                events.filterIsInstance<ProviderEvent.BlockDelta>()
                    .filter { it.kind == AssistantBlockKind.TEXT }
                    .joinToString("") { it.delta }
            )
        }
    }

    @Test
    fun completeSplitsVisibleBlocksWhenDeltaTypeChanges() {
        val body = buildString {
            append(sseChunk(JSONObject().put("reasoning_content", "先分析")))
            append(sseChunk(JSONObject().put("content", "先说明")))
            append(sseChunk(JSONObject().put("reasoning_content", "再确认")))
            append(sseChunk(JSONObject().put("content", "最终回答"), finishReason = "stop"))
            append("data: [DONE]\n\n")
        }

        withSseServer(body) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl),
                runController = AgentRunController(),
                onEvent = events::add,
            )

            assertEquals(
                listOf(
                    "start:THINKING:0",
                    "delta:THINKING:0:先分析",
                    "end:THINKING:0",
                    "start:TEXT:1",
                    "delta:TEXT:1:先说明",
                    "end:TEXT:1",
                    "start:THINKING:2",
                    "delta:THINKING:2:再确认",
                    "end:THINKING:2",
                    "start:TEXT:3",
                    "delta:TEXT:3:最终回答",
                    "end:TEXT:3",
                ),
                events.mapNotNull { event ->
                    when (event) {
                        is ProviderEvent.BlockStart -> "start:${event.kind}:${event.index}"
                        is ProviderEvent.BlockDelta -> "delta:${event.kind}:${event.index}:${event.delta}"
                        is ProviderEvent.BlockEnd -> "end:${event.kind}:${event.index}"
                        else -> null
                    }
                },
            )
        }
    }

    @Test
    fun completeAcceptsFinishReasonWhenServerClosesWithoutDone() {
        val usage = JSONObject()
            .put("prompt_tokens", 10)
            .put("completion_tokens", 2)
            .put("total_tokens", 12)
        val body = buildString {
            append(sseChunk(JSONObject().put("content", "完成")))
            append(sseChunk(null, finishReason = "stop"))
            append(usageChunk(usage))
        }

        withSseServer(body) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            val response = OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl),
                runController = AgentRunController(),
                onEvent = events::add
            )

            assertEquals("完成", response.assistantMessage.getString("content"))
            assertEquals(
                12,
                events.filterIsInstance<ProviderEvent.Usage>().single().usage.contextTokens
            )
        }
    }

    @Test
    fun completeRejectsOpenRouterMidStreamError() {
        val body = buildString {
            append(sseChunk(JSONObject().put("content", "部分内容")))
            append(
                sseErrorChunk(
                    code = 502,
                    message = "Provider disconnected unexpectedly",
                    errorType = "provider_unavailable",
                )
            )
        }

        withSseServer(body) { baseUrl ->
            val thrown = runCatching {
                OpenAiChatCompletionsProvider.complete(
                    request = providerRequest(baseUrl) {
                        it.copy(providerSourceType = "openrouter")
                    },
                    runController = AgentRunController()
                )
            }.exceptionOrNull()

            assertNotNull(thrown)
            assertTrue(thrown is IllegalStateException)
            assertTrue(thrown?.message.orEmpty().contains("Provider disconnected unexpectedly"))
            assertTrue(thrown?.message.orEmpty().contains("provider_unavailable"))
        }
    }

    @Test
    fun completeDoesNotRequestDeprecatedOpenRouterUsageOption() {
        val requestBody = AtomicReference<String>()
        val body = buildString {
            append(": OPENROUTER PROCESSING\n\n")
            append(sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"))
            append("data: [DONE]\n\n")
        }

        withSseServer(body, onRequest = { requestBody.set(it) }) { baseUrl ->
            OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl) {
                    it.copy(providerSourceType = "openrouter")
                },
                runController = AgentRunController(),
            )

            assertTrue(!JSONObject(requestBody.get()).has("stream_options"))
        }
    }

    @Test
    fun requestMergesSystemMessagesAtTheBeginningForStrictChatTemplates() {
        val requestBody = AtomicReference<String>()
        val body = buildString {
            append(sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"))
            append("data: [DONE]\n\n")
        }

        withSseServer(body, onRequest = requestBody::set) { baseUrl ->
            val request = providerRequest(baseUrl).copy(
                messages = JSONArray()
                    .put(JSONObject().put("role", "system").put("content", "基础约束"))
                    .put(JSONObject().put("role", "user").put("content", "旧问题"))
                    .put(JSONObject().put("role", "system").put("content", "动态上下文"))
                    .put(JSONObject().put("role", "assistant").put("content", "旧回答"))
                    .put(JSONObject().put("role", "user").put("content", "当前问题")),
            )

            OpenAiChatCompletionsProvider.complete(request, AgentRunController())
        }

        val sent = JSONObject(requestBody.get()).getJSONArray("messages")
        assertEquals(listOf("system", "user", "assistant", "user"), sent.roles())
        assertEquals("基础约束\n\n动态上下文", sent.getJSONObject(0).getString("content"))
    }

    @Test
    fun completeAccumulatesChunkedToolCalls() {
        val body = buildString {
            append(sseChunk(JSONObject().put("reasoning_content", "需要调用工具。")))
            append(
                sseChunk(
                    JSONObject().put(
                        "tool_calls",
                        JSONArray().put(
                            JSONObject()
                                .put("index", 0)
                                .put("id", "call_1")
                                .put("type", "function")
                                .put(
                                    "function",
                                    JSONObject()
                                        .put("name", "term")
                                        .put("arguments", "{\"a\"")
                                )
                        )
                    )
                )
            )
            append(
                sseChunk(
                    JSONObject().put(
                        "tool_calls",
                        JSONArray().put(
                            JSONObject()
                                .put("index", 0)
                                .put(
                                    "function",
                                    JSONObject()
                                        .put("name", "inal")
                                        .put("arguments", ":1}")
                                )
                        )
                    ),
                    finishReason = "tool_calls"
                )
            )
            append("data: [DONE]\n\n")
        }

        withSseServer(body) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            val response = OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl),
                runController = AgentRunController(),
                onEvent = events::add
            )

            val toolCall = response.assistantMessage
                .getJSONArray("tool_calls")
                .getJSONObject(0)
            assertEquals("call_1", toolCall.getString("id"))
            assertEquals("terminal", toolCall.getJSONObject("function").getString("name"))
            assertEquals("{\"a\":1}", toolCall.getJSONObject("function").getString("arguments"))
            assertEquals("需要调用工具。", response.assistantMessage.getString("reasoning_content"))
            assertEquals(
                "需要调用工具。",
                events.filterIsInstance<ProviderEvent.BlockDelta>()
                    .filter { it.kind == AssistantBlockKind.THINKING }
                    .joinToString("") { it.delta }
            )
            assertEquals(2, events.filterIsInstance<ProviderEvent.BlockDelta>().count { it.kind == AssistantBlockKind.TOOL_CALL })
        }
    }

    @Test
    fun completeParsesReasoningUsageAndMergesExtraBody() {
        val usage = JSONObject()
            .put("prompt_tokens", 10)
            .put("completion_tokens", 8)
            .put("total_tokens", 18)
            .put(
                "completion_tokens_details",
                JSONObject().put("reasoning_tokens", 5)
            )
            .put(
                "prompt_tokens_details",
                JSONObject().put("cached_tokens", 3)
            )
        val body = buildString {
            append(sseChunk(JSONObject().put("reasoning_content", "先分析")))
            append(sseChunk(JSONObject().put("content", "结果"), finishReason = "stop"))
            append(usageChunk(usage))
            append("data: [DONE]\n\n")
        }

        val requestBody = AtomicReference<String>()
        withSseServer(body, onRequest = { requestBody.set(it) }) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            val response = OpenAiChatCompletionsProvider.complete(
                request = providerRequest(
                    baseUrl = baseUrl,
                    configTransform = {
                        it.copy(
                            thinkingEnabled = true,
                            extraBodyJson = """{"enable_thinking":false,"thinking_budget":50}"""
                        )
                    }
                ),
                runController = AgentRunController(),
                onEvent = events::add
            )

            assertEquals("结果", response.assistantMessage.getString("content"))
            assertEquals("先分析", response.assistantMessage.getString("reasoning_content"))
            val parsedUsage = events.filterIsInstance<ProviderEvent.Usage>().single().usage
            assertEquals(18, parsedUsage.contextTokens)
            assertEquals(10, parsedUsage.inputTokens)
            assertEquals(8, parsedUsage.outputTokens)
            assertEquals(5, parsedUsage.reasoningTokens)
            assertEquals(3, parsedUsage.cachedTokens)

            val request = JSONObject(requestBody.get())
            assertEquals(false, request.getBoolean("enable_thinking"))
            assertEquals(50, request.getInt("thinking_budget"))
            assertTrue(
                request.getJSONObject("stream_options").getBoolean("include_usage")
            )
        }
    }

    @Test
    fun offUsesTheThinkingSwitchDeclaredByTheGatewayCatalog() {
        val (switchModel, _, effortModel) = customGatewayCatalogModels()

        fun offRequest(model: Model): JSONObject {
            val capabilities = requireNotNull(ReasoningCapabilityResolver.resolve(ProviderSourceTypes.CUSTOM, model))
            assertTrue(ReasoningEffort.OFF in capabilities.selectableEfforts)
            return buildCustomGatewayRequest(model, ReasoningEffort.OFF)
        }

        val overriddenModel = switchModel.copy(
            reasoningOverride = true,
            reasoningCapabilitiesOverride = ModelReasoningCapabilities(canDisable = true),
        )
        for (model in listOf(switchModel, overriddenModel)) {
            val request = offRequest(model)
            assertEquals(false, request.getBoolean("enable_thinking"))
            assertEquals(false, request.has("reasoning_effort"))
        }
        val request = offRequest(effortModel)
        assertEquals("none", request.getString("reasoning_effort"))
        assertEquals(false, request.has("enable_thinking"))
    }

    @Test
    fun customGatewayReconcilesReasoningEffortWithEnableThinkingOverrides() {
        val (switchModel, defaultDisabledSwitchModel, effortModel) = customGatewayCatalogModels()
        val disableExtraBody = """{"enable_thinking":false}"""
        val disableCustomBody = listOf(CustomBody("enable_thinking", JsonPrimitive(false)))

        val defaultRequest = buildCustomGatewayRequest(
            switchModel,
            ReasoningEffort.DEFAULT,
            extraBodyJson = disableExtraBody,
        )
        assertEquals(false, defaultRequest.getBoolean("enable_thinking"))
        assertEquals(false, defaultRequest.has("reasoning_effort"))

        val defaultCustomBodyRequest = buildCustomGatewayRequest(
            switchModel,
            ReasoningEffort.DEFAULT,
            customBody = disableCustomBody,
        )
        assertEquals(false, defaultCustomBodyRequest.getBoolean("enable_thinking"))
        assertEquals(false, defaultCustomBodyRequest.has("reasoning_effort"))

        val plainSwitchHigh = buildCustomGatewayRequest(switchModel, ReasoningEffort.HIGH)
        assertEquals("high", plainSwitchHigh.getString("reasoning_effort"))
        assertEquals(false, plainSwitchHigh.has("enable_thinking"))

        for (request in listOf(
            buildCustomGatewayRequest(switchModel, ReasoningEffort.HIGH, extraBodyJson = disableExtraBody),
            buildCustomGatewayRequest(switchModel, ReasoningEffort.HIGH, customBody = disableCustomBody),
            buildCustomGatewayRequest(defaultDisabledSwitchModel, ReasoningEffort.HIGH),
        )) {
            assertEquals("high", request.getString("reasoning_effort"))
            assertEquals(true, request.getBoolean("enable_thinking"))
        }

        val switchOffRequest = buildCustomGatewayRequest(
            switchModel,
            ReasoningEffort.OFF,
            extraBodyJson = """{"enable_thinking":true,"reasoning_effort":"high"}""",
        )
        assertEquals(false, switchOffRequest.getBoolean("enable_thinking"))
        assertEquals(false, switchOffRequest.has("reasoning_effort"))

        for (request in listOf(
            buildCustomGatewayRequest(effortModel, ReasoningEffort.HIGH, extraBodyJson = disableExtraBody),
            buildCustomGatewayRequest(effortModel, ReasoningEffort.HIGH, customBody = disableCustomBody),
        )) {
            assertEquals("high", request.getString("reasoning_effort"))
            assertEquals(false, request.has("enable_thinking"))
        }

        val effortHighWithManualEnable = buildCustomGatewayRequest(
            effortModel,
            ReasoningEffort.HIGH,
            extraBodyJson = """{"enable_thinking":true}""",
        )
        assertEquals("high", effortHighWithManualEnable.getString("reasoning_effort"))
        assertEquals(true, effortHighWithManualEnable.getBoolean("enable_thinking"))

        val effortOffWithManualEnable = buildCustomGatewayRequest(
            effortModel,
            ReasoningEffort.OFF,
            extraBodyJson = """{"enable_thinking":true}""",
        )
        assertEquals("none", effortOffWithManualEnable.getString("reasoning_effort"))
        assertEquals(false, effortOffWithManualEnable.has("enable_thinking"))
    }

    @Test
    fun customGatewaySendsTheBudgetParameterDeclaredByTheCatalog() {
        val catalog = """{"data":[
            {"id":"thinking-model","supported_parameters":["thinking_budget"]},
            {"id":"reasoning-model","supported_parameters":["reasoning_budget"]},
            {"id":"mixed-model","supported_parameters":["reasoning_budget","reasoning_effort"],
             "reasoning":{"supported_efforts":["none","high"]}},
            {"id":"switch-model","supported_parameters":["reasoning_budget","enable_thinking"],
             "reasoning":{"default_enabled":false,"max_budget_tokens":6000}},
            {"id":"off-model","supported_parameters":["thinking_budget"],
             "reasoning":{"supported_efforts":["none"]}}
        ]}"""
        val requestBody = AtomicReference<String>()
        val response = sseChunk(JSONObject().put("content", "ok"), finishReason = "stop") + "data: [DONE]\n\n"
        withSseServer(response, onRequest = requestBody::set, catalogBody = catalog) { baseUrl ->
            val provider = OpenAiCompatibleProviderSetting(
                id = "gateway-fixture", name = "Gateway", baseUrl = baseUrl,
                sourceType = ProviderSourceTypes.CUSTOM,
            )
            val models = runBlocking { RemoteModelFetcher.fetch(provider).getOrThrow().associateBy(Model::modelId) }
            fun send(model: Model, effort: ReasoningEffort, extraBody: String = ""): JSONObject {
                val request = providerRequest(baseUrl) {
                    it.copy(
                        providerSourceType = provider.sourceType, model = model.modelId,
                        reasoningCapabilities = RuntimeConfigRepository.reasoningCapabilities(provider, model),
                        reasoningEffort = effort, extraBodyJson = extraBody,
                    )
                }
                OpenAiChatCompletionsProvider.complete(request, AgentRunController())
                return JSONObject(requestBody.get())
            }

            for ((modelId, parameter) in listOf("thinking-model" to "thinking_budget", "reasoning-model" to "reasoning_budget")) {
                val sent = send(models.getValue(modelId), ReasoningEffort.HIGH, """{"reasoning_effort":"low"}""")
                assertEquals(8_192, sent.optInt(parameter))
                assertEquals(false, sent.has("reasoning_effort"))
                assertEquals(false, sent.has("enable_thinking"))
            }

            val mixedModel = models.getValue("mixed-model")
            val mixedBody = """{"reasoning_budget":1000}"""
            val mixed = send(mixedModel, ReasoningEffort.HIGH, mixedBody)
            assertEquals("high", mixed.getString("reasoning_effort"))
            assertEquals(false, mixed.has("reasoning_budget"))

            val mixedDefault = send(mixedModel, ReasoningEffort.DEFAULT, mixedBody)
            assertEquals(1_000, mixedDefault.getInt("reasoning_budget"))
            assertEquals(false, mixedDefault.has("reasoning_effort"))

            val mixedOff = send(
                mixedModel, ReasoningEffort.OFF,
                """{"reasoning_budget":1000,"reasoning_effort":"high"}""",
            )
            assertEquals("none", mixedOff.getString("reasoning_effort"))
            assertEquals(false, mixedOff.has("reasoning_budget"))
            assertEquals(false, mixedOff.has("enable_thinking"))

            val switchModel = models.getValue("switch-model").copy(
                reasoningOverride = true,
                reasoningCapabilitiesOverride = ModelReasoningCapabilities(
                    supportedEfforts = listOf(ReasoningEffort.HIGH), defaultEnabled = true, canDisable = true,
                ),
            )
            val enabledByCatalog = send(switchModel, ReasoningEffort.HIGH)
            assertEquals(true, enabledByCatalog.getBoolean("enable_thinking"))
            assertEquals(6_000, enabledByCatalog.getInt("reasoning_budget"))
            assertEquals(false, enabledByCatalog.has("reasoning_effort"))

            val enabled = send(switchModel, ReasoningEffort.HIGH, """{"enable_thinking":false,"reasoning_budget":1000}""")
            assertEquals(true, enabled.getBoolean("enable_thinking"))
            assertEquals(6_000, enabled.getInt("reasoning_budget"))
            assertEquals(false, enabled.has("reasoning_effort"))

            val disabled = send(
                switchModel, ReasoningEffort.OFF,
                """{"enable_thinking":true,"reasoning_budget":1000,"reasoning_effort":"high"}""",
            )
            assertEquals(false, disabled.getBoolean("enable_thinking"))
            assertEquals(false, disabled.has("reasoning_budget"))
            assertEquals(false, disabled.has("reasoning_effort"))

            val offWithoutSwitch = send(
                models.getValue("off-model"), ReasoningEffort.OFF,
                """{"thinking_budget":1000,"reasoning_effort":"high"}""",
            )
            assertEquals("none", offWithoutSwitch.getString("reasoning_effort"))
            assertEquals(false, offWithoutSwitch.has("thinking_budget"))
            assertEquals(false, offWithoutSwitch.has("enable_thinking"))
        }
    }

    private fun customGatewayCatalogModels(): Triple<Model, Model, Model> {
        val (switchModel, defaultDisabledSwitchModel, effortModel) = RemoteModelFetcher.parseOpenAiModels(
            """{"data":[
               {"id":"switch-model","supported_parameters":["enable_thinking"],"reasoning_levels":["low","high"]},
               {"id":"default-disabled-switch-model","supported_parameters":["enable_thinking"],
                "reasoning":{"supported_efforts":["low","high"],"default_enabled":false}},
               {"id":"effort-model","reasoning_levels":["none","low","high"]}
            ]}""",
        )
        return Triple(switchModel, defaultDisabledSwitchModel, effortModel)
    }

    private fun buildCustomGatewayRequest(
        model: Model,
        effort: ReasoningEffort,
        extraBodyJson: String = "",
        customBody: List<CustomBody> = emptyList(),
    ): JSONObject {
        val capabilities = requireNotNull(ReasoningCapabilityResolver.resolve(ProviderSourceTypes.CUSTOM, model))
        val request = providerRequest("https://gateway.example/v1") {
            it.copy(
                model = model.modelId,
                reasoningEffort = effort,
                reasoningCapabilities = capabilities,
                extraBodyJson = extraBodyJson,
                customBody = customBody,
            )
        }
        return OpenAiChatCompletionsProvider.buildRequestJson(request.config, request.messages, request.tools)
    }

    @Test
    fun moonshotKimiK3CatalogOnlyOffersEffortsTheRequestCanEncode() {
        val catalog = """{"data":[
            {"id":"kimi-k3","reasoning":{"supported_efforts":["low","high"]}},
            {"id":"kimi-k3-optional","reasoning":{"mandatory":false}},
            {"id":"kimi-k3-off","reasoning":{"supported_efforts":["off","low","high"]}},
            {"id":"kimi-k3-none","reasoning":{"supported_efforts":["none","low","high"]}},
            {"id":"kimi-k3-switch","supported_parameters":["enable_thinking"]},
            {"id":"kimi-k3-minimal","reasoning":{"supported_efforts":["minimal"]}},
            {"id":"kimi-k3-empty","reasoning":{"supported_efforts":[]}},
            {"id":"kimi-k3-unknown","reasoning":{"supported_efforts":["turbo"]}}
        ]}"""
        withImportedChatModels(ProviderSourceTypes.MOONSHOT, catalog) { provider, models ->
            val lowHigh = listOf(ReasoningEffort.DEFAULT, ReasoningEffort.LOW, ReasoningEffort.HIGH)
            val expected = mapOf(
                "kimi-k3" to lowHigh,
                "kimi-k3-optional" to lowHigh + ReasoningEffort.MAX,
                "kimi-k3-off" to lowHigh,
                "kimi-k3-none" to lowHigh,
                "kimi-k3-switch" to lowHigh + ReasoningEffort.MAX,
                "kimi-k3-minimal" to listOf(ReasoningEffort.DEFAULT),
                "kimi-k3-empty" to lowHigh + ReasoningEffort.MAX,
                "kimi-k3-unknown" to lowHigh + ReasoningEffort.MAX,
            )
            for ((modelId, efforts) in expected) {
                val model = models.getValue(modelId)
                val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
                assertEquals(modelId, efforts, config.reasoningCapabilities?.selectableEfforts)
                val body = buildReasoningRequest(config, efforts.last())
                if (efforts.last() == ReasoningEffort.DEFAULT) {
                    assertEquals(modelId, false, body.has("reasoning_effort"))
                } else {
                    assertEquals(modelId, efforts.last().wireValue, body.getString("reasoning_effort"))
                }
            }
        }
    }

    @Test
    fun defaultOnlyCatalogModelsIgnoreRemoteExplicitEfforts() {
        val models = mapOf(
            ProviderSourceTypes.MOONSHOT to "kimi-k2.7-code",
            ProviderSourceTypes.MINIMAX to "MiniMax-M3",
        )
        for ((sourceType, modelId) in models) {
            val catalog = """{"data":[{"id":"$modelId","reasoning":{"supported_efforts":["off","high"]}}]}"""
            withImportedChatModels(sourceType, catalog) { provider, imported ->
                val model = imported.getValue(modelId)
                val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
                val expected = listOf(ReasoningEffort.DEFAULT)
                assertEquals(modelId, expected, config.reasoningCapabilities?.selectableEfforts)
                val body = buildReasoningRequest(config, ReasoningEffort.DEFAULT)
                assertEquals(modelId, false, body.has("reasoning_effort"))
                assertEquals(modelId, false, body.has("thinking"))
                assertEquals(modelId, false, body.has("thinking_budget"))
                assertEquals(modelId, false, body.has("enable_thinking"))
            }
        }
    }

    @Test
    fun bailianKimiK27CodeOnlyOffersDefaultAndOmitsThinkingParameters() {
        val catalog = """{"data":[
            {"id":"kimi-k2.7-code","reasoning":{"supported_efforts":["off","high"]}},
            {"id":"kimi-k2.7-code-2026","reasoning":{"mandatory":false,"supported_efforts":["low","max"]},
                "supported_parameters":["enable_thinking","thinking_budget"]}
        ]}"""
        val requestBody = AtomicReference<String>()
        withSseServer(
            body = sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"),
            onRequest = { requestBody.set(it) },
            catalogBody = catalog,
        ) { baseUrl ->
            val provider = OpenAiCompatibleProviderSetting(
                id = "bailian-fixture", name = "Bailian", baseUrl = baseUrl, sourceType = ProviderSourceTypes.BAILIAN,
            )
            val models = runBlocking { RemoteModelFetcher.fetch(provider).getOrThrow() }.associateBy { it.modelId }
            for (modelId in listOf("kimi-k2.7-code", "kimi-k2.7-code-2026")) {
                val config = RuntimeConfigRepository.buildRuntimeConfig(provider, models.getValue(modelId))
                assertEquals(modelId, listOf(ReasoningEffort.DEFAULT), config.reasoningCapabilities?.selectableEfforts)
                assertEquals(modelId, ReasoningEffort.DEFAULT, config.reasoningEffort)

                OpenAiChatCompletionsProvider.complete(
                    request = providerRequest(baseUrl) { config },
                    runController = AgentRunController(),
                )

                val request = JSONObject(requireNotNull(requestBody.get()))
                assertEquals(modelId, request.getString("model"))
                assertEquals(modelId, false, request.has("reasoning_effort"))
                assertEquals(modelId, false, request.has("thinking"))
                assertEquals(modelId, false, request.has("thinking_budget"))
                assertEquals(modelId, false, request.has("enable_thinking"))
            }
        }
    }

    @Test
    fun manualAndLegacyKimiK27CodeModelsSendRequestsUsingServerDefault() {
        val requestBody = AtomicReference<String>()
        withSseServer(
            body = sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"),
            onRequest = { requestBody.set(it) },
        ) { baseUrl ->
            for (sourceType in listOf(ProviderSourceTypes.BAILIAN, ProviderSourceTypes.MOONSHOT)) {
                val provider = OpenAiCompatibleProviderSetting(
                    id = "$sourceType-manual", name = sourceType, baseUrl = baseUrl, sourceType = sourceType,
                )
                val model = Model(id = "manual-model", modelId = "kimi-k2.7-code", displayName = "Kimi K2.7 Code")
                val legacy = model.copy(reasoningOverride = false)
                for (configuredModel in listOf(model, legacy)) {
                    val config = RuntimeConfigRepository.buildRuntimeConfig(provider, configuredModel)
                    val case = "$sourceType reasoningOverride=${configuredModel.reasoningOverride}"
                    assertEquals(case, listOf(ReasoningEffort.DEFAULT), config.reasoningCapabilities?.selectableEfforts)
                    assertEquals(case, ReasoningEffort.DEFAULT, config.reasoningEffort)

                    OpenAiChatCompletionsProvider.complete(
                        request = providerRequest(baseUrl) { config },
                        runController = AgentRunController(),
                    )

                    val request = JSONObject(requireNotNull(requestBody.getAndSet(null)))
                    assertEquals(case, model.modelId, request.getString("model"))
                    assertEquals(case, false, request.has("reasoning_effort"))
                    assertEquals(case, false, request.has("thinking"))
                    assertEquals(case, false, request.has("thinking_budget"))
                    assertEquals(case, false, request.has("enable_thinking"))
                }
            }
        }
    }

    @Test
    fun bailianKimiK27CodeRejectsExplicitEffortsFromConflictingCapabilities() {
        val config = providerRequest("https://gateway.example/v1").config.copy(
            providerSourceType = ProviderSourceTypes.BAILIAN,
            model = "kimi-k2.7-code",
            reasoningCapabilities = ModelReasoningCapabilities(
                supportedEfforts = listOf(ReasoningEffort.HIGH),
                canDisable = true,
            ),
        )
        for (effort in listOf(ReasoningEffort.OFF, ReasoningEffort.HIGH)) {
            assertThrows(IllegalArgumentException::class.java) {
                buildReasoningRequest(config, effort)
            }
        }
    }

    @Test
    fun toggleOnlyCatalogModelsOfferOffAndEncodeDisabledThinking() {
        val models = mapOf(
            ProviderSourceTypes.MOONSHOT to listOf("kimi-k2.5", "kimi-k2.6"),
            ProviderSourceTypes.BAILIAN to listOf("kimi-k2.5"),
            ProviderSourceTypes.MIMO to listOf("mimo-v2.6-pro"),
        )
        for ((sourceType, modelIds) in models) {
            val entries = modelIds.joinToString(",") {
                """{"id":"$it","reasoning":{"supported_efforts":["high"]}}"""
            }
            withImportedChatModels(sourceType, """{"data":[$entries]}""") { provider, imported ->
                for (modelId in modelIds) {
                    val model = imported.getValue(modelId)
                    val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
                    val expected = listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT)
                    assertEquals(modelId, expected, config.reasoningCapabilities?.selectableEfforts)
                    val body = buildReasoningRequest(config, ReasoningEffort.OFF)
                    assertEquals(modelId, "disabled", body.getJSONObject("thinking").getString("type"))
                    assertEquals(modelId, false, body.has("reasoning_effort"))
                }
            }
        }
    }

    @Test
    fun stepFunCatalogFiltersEffortsPerModelAndEncodesTheRemainingEfforts() {
        val catalog = """{"data":[
            {"id":"step-5-preview","reasoning":{"supported_efforts":["off","low","medium","high","max"]}},
            {"id":"step-3.5-flash-2603","reasoning":{"supported_efforts":["off","low","medium","high","max"]}}
        ]}"""
        withImportedChatModels(ProviderSourceTypes.STEPFUN, catalog) { provider, imported ->
            val expected = mapOf(
                "step-5-preview" to listOf(ReasoningEffort.DEFAULT, ReasoningEffort.LOW, ReasoningEffort.MEDIUM, ReasoningEffort.HIGH),
                "step-3.5-flash-2603" to listOf(ReasoningEffort.DEFAULT, ReasoningEffort.LOW, ReasoningEffort.HIGH),
            )
            for ((modelId, efforts) in expected) {
                val model = imported.getValue(modelId)
                val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
                assertEquals(modelId, efforts, config.reasoningCapabilities?.selectableEfforts)
                val effort = if (ReasoningEffort.MEDIUM in efforts) ReasoningEffort.MEDIUM else ReasoningEffort.LOW
                assertEquals(modelId, effort.wireValue, buildReasoningRequest(config, effort).getString("reasoning_effort"))
                assertThrows(IllegalArgumentException::class.java) {
                    buildReasoningRequest(config, ReasoningEffort.OFF)
                }
            }
        }
    }

    @Test
    fun stepFunCatalogModelWithoutReasoningOmitsReasoningFields() {
        val catalog = """{"data":[{"id":"step-5-preview","reasoning":false}]}"""
        withImportedChatModels(ProviderSourceTypes.STEPFUN, catalog) { provider, imported ->
            val config = RuntimeConfigRepository.buildRuntimeConfig(provider, imported.getValue("step-5-preview"))
            assertEquals(null, config.reasoningCapabilities)
            assertEquals(ReasoningEffort.OFF, config.reasoningEffort)

            val body = buildReasoningRequest(config, config.reasoningEffort)
            assertEquals(false, body.has("reasoning_effort"))
            assertEquals(false, body.has("enable_thinking"))
            assertEquals(false, body.has("thinking"))
        }
    }

    @Test
    fun bailianKimiToggleDoesNotReplaceTheCatalogEfforts() {
        val catalog = """{"data":[{"id":"kimi-k2.5","reasoning_levels":["low","high"]}]}"""
        withImportedChatModels(ProviderSourceTypes.BAILIAN, catalog) { provider, imported ->
            val model = imported.getValue("kimi-k2.5")
            val namedEfforts = listOf(ReasoningEffort.LOW, ReasoningEffort.HIGH)
            assertEquals(namedEfforts, model.reasoningCapabilities?.supportedEfforts)
            val chat = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
            assertEquals(listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT), chat.reasoningCapabilities?.selectableEfforts)
            assertEquals("disabled", buildReasoningRequest(chat, ReasoningEffort.OFF).getJSONObject("thinking").getString("type"))

            val responses = provider.copy(endpointMode = OpenAiEndpointMode.RESPONSES)
            val visible = RuntimeConfigRepository.reasoningCapabilities(responses, model)?.selectableEfforts
            assertEquals(listOf(ReasoningEffort.DEFAULT) + namedEfforts, visible)
        }
    }

    @Test
    fun deepSeekAndQwenCatalogFilterMinimalAndKeepTheirRequestEncodings() {
        val deepSeek = """{"data":[{"id":"deepseek-v4-flash","reasoning":{"supported_efforts":["minimal","medium","high"]}}]}"""
        withImportedChatModels(ProviderSourceTypes.DEEPSEEK, deepSeek) { provider, imported ->
            val model = imported.getValue("deepseek-v4-flash")
            val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
            val efforts = listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT, ReasoningEffort.MEDIUM, ReasoningEffort.HIGH)
            assertEquals(efforts, config.reasoningCapabilities?.selectableEfforts)
            val body = buildReasoningRequest(config, ReasoningEffort.MEDIUM)
            assertEquals("high", body.getString("reasoning_effort"))
        }

        val bailian = """{"data":[{"id":"qwen3.7-plus","reasoning":{"supported_efforts":["minimal","high"]}}]}"""
        withImportedChatModels(ProviderSourceTypes.BAILIAN, bailian) { provider, imported ->
            val model = imported.getValue("qwen3.7-plus")
            val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
            val efforts = listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT, ReasoningEffort.HIGH)
            assertEquals(efforts, config.reasoningCapabilities?.selectableEfforts)
            val body = buildReasoningRequest(config, ReasoningEffort.HIGH)
            assertEquals(32_768, body.getInt("thinking_budget"))
            assertEquals(false, body.has("reasoning_effort"))
        }
    }

    @Test
    fun missingCapabilitiesStillRejectKnownInvalidEffortsAndAllowOrdinaryLegacyRequests() {
        val base = providerRequest("https://gateway.example/v1").config.copy(
            reasoningCapabilities = null, reasoningEffort = null, thinkingEnabled = false,
        )
        val kimi = base.copy(providerSourceType = ProviderSourceTypes.MOONSHOT, model = "kimi-k3")
        assertThrows(IllegalArgumentException::class.java) {
            buildReasoningRequest(kimi, ReasoningEffort.OFF)
        }

        val body = buildReasoningRequest(base.copy(model = "plain-chat"), null)
        assertEquals(false, body.has("reasoning_effort"))
        assertEquals(false, body.has("thinking"))
        assertEquals(false, body.has("enable_thinking"))
    }

    @Test
    fun completeSendsOrdinaryMiniMaxModelWithTheRuntimeOffDefault() {
        val requestBody = AtomicReference<String>()
        withSseServer(
            body = sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"),
            onRequest = { requestBody.set(it) },
        ) { baseUrl ->
            val provider = OpenAiCompatibleProviderSetting(
                id = "manual-minimax",
                name = "MiniMax",
                baseUrl = baseUrl,
                sourceType = ProviderSourceTypes.MINIMAX,
            )
            val model = Model(id = "manual-model", modelId = "MiniMax-M3", displayName = "MiniMax M3")
            val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
            assertEquals(null, config.reasoningCapabilities)
            assertEquals(ReasoningEffort.OFF, config.reasoningEffort)

            OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl) { config },
                runController = AgentRunController(),
            )

            val request = JSONObject(requireNotNull(requestBody.get()))
            assertEquals(model.modelId, request.getString("model"))
            assertEquals(false, request.has("reasoning_effort"))
            assertEquals(false, request.has("thinking"))
            assertEquals(false, request.has("enable_thinking"))
        }
    }

    private fun withImportedChatModels(
        sourceType: String,
        catalog: String,
        check: (OpenAiCompatibleProviderSetting, Map<String, Model>) -> Unit,
    ) {
        withSseServer(body = "", catalogBody = catalog) { baseUrl ->
            val provider = OpenAiCompatibleProviderSetting(
                id = "$sourceType-fixture", name = sourceType, baseUrl = baseUrl, sourceType = sourceType,
            )
            val models = runBlocking { RemoteModelFetcher.fetch(provider).getOrThrow() }.associateBy { it.modelId }
            check(provider, models)
        }
    }

    private fun buildReasoningRequest(config: AgentModelClient.ModelConfig, effort: ReasoningEffort?): JSONObject {
        val request = providerRequest(config.baseUrl) { config.copy(reasoningEffort = effort) }
        return OpenAiChatCompletionsProvider.buildRequestJson(request.config, request.messages, request.tools)
    }

    @Test
    fun siliconFlowImportedNamedEffortIsSentAsNamedEffort() {
        val catalog = """{"data":[{"id":"deepseek-ai/DeepSeek-V4-Flash",
            "reasoning_levels":["high","max"]}]}"""
        val requestBody = AtomicReference<String>()
        val response = sseChunk(JSONObject().put("content", "ok"), finishReason = "stop") + "data: [DONE]\n\n"
        withSseServer(response, onRequest = requestBody::set, catalogBody = catalog) { baseUrl ->
            val provider = OpenAiCompatibleProviderSetting(
                id = "siliconflow-fixture", name = "SiliconFlow", baseUrl = baseUrl,
                sourceType = ProviderSourceTypes.SILICONFLOW,
            )
            val model = runBlocking { RemoteModelFetcher.fetch(provider).getOrThrow().single() }
            val capabilities = requireNotNull(RuntimeConfigRepository.reasoningCapabilities(provider, model))
            assertEquals(listOf(ReasoningEffort.DEFAULT, ReasoningEffort.HIGH, ReasoningEffort.MAX), capabilities.selectableEfforts)
            val request = providerRequest(baseUrl) {
                it.copy(
                    providerSourceType = provider.sourceType, model = model.modelId,
                    reasoningCapabilities = capabilities, reasoningEffort = ReasoningEffort.HIGH,
                )
            }
            OpenAiChatCompletionsProvider.complete(request, AgentRunController())
        }

        val sent = JSONObject(requestBody.get())
        assertEquals("high", sent.optString("reasoning_effort"))
        assertEquals(false, sent.has("thinking_budget"))
    }

    @Test
    fun siliconFlowImportsNamedAndBudgetModelsWithTheirOwnRequestParameters() {
        val catalog = """{"data":[
            {"id":"deepseek-ai/DeepSeek-V4-Flash","reasoning_levels":["none","low","high","xhigh","max"],
             "supported_parameters":["enable_thinking","thinking_budget"]},
            {"id":"Pro/deepseek-ai/DeepSeek-V4"},
            {"id":"Pro/zai-org/GLM-5.2"},
            {"id":"Qwen/Qwen3-8B","supported_parameters":["enable_thinking","thinking_budget"]}
        ]}"""
        val requestBody = AtomicReference<String>()
        val response = sseChunk(JSONObject().put("content", "ok"), finishReason = "stop") + "data: [DONE]\n\n"
        withSseServer(response, onRequest = requestBody::set, catalogBody = catalog) { baseUrl ->
            val provider = OpenAiCompatibleProviderSetting(
                id = "siliconflow-fixture", name = "SiliconFlow", baseUrl = baseUrl,
                sourceType = ProviderSourceTypes.SILICONFLOW,
            )
            val (flash, pro, glm, budget) = runBlocking { RemoteModelFetcher.fetch(provider).getOrThrow() }
            fun send(model: Model, effort: ReasoningEffort, extraBody: String = ""): JSONObject {
                val request = providerRequest(baseUrl) {
                    it.copy(
                        providerSourceType = provider.sourceType, model = model.modelId,
                        reasoningCapabilities = RuntimeConfigRepository.reasoningCapabilities(provider, model),
                        reasoningEffort = effort, extraBodyJson = extraBody,
                    )
                }
                OpenAiChatCompletionsProvider.complete(request, AgentRunController())
                return JSONObject(requestBody.get())
            }

            val namedEfforts = listOf(ReasoningEffort.DEFAULT, ReasoningEffort.HIGH, ReasoningEffort.MAX)
            assertEquals(listOf(ReasoningEffort.OFF) + namedEfforts, flash.reasoningCapabilities?.selectableEfforts)
            assertEquals(namedEfforts, pro.reasoningCapabilities?.selectableEfforts)
            assertEquals(namedEfforts, glm.reasoningCapabilities?.selectableEfforts)
            assertTrue(budget.reasoningCapabilities?.supportsBudget == true)

            for (model in listOf(flash, pro, glm)) {
                for (effort in listOf(ReasoningEffort.HIGH, ReasoningEffort.MAX)) {
                    val sent = send(model, effort, """{"enable_thinking":false,"thinking_budget":1024}""")
                    assertEquals(effort.wireValue, sent.getString("reasoning_effort"))
                    assertTrue(sent.getBoolean("enable_thinking"))
                    assertEquals(false, sent.has("thinking_budget"))
                }
            }

            val off = send(flash, ReasoningEffort.OFF, """{"reasoning_effort":"max","thinking_budget":1024}""")
            assertEquals(false, off.getBoolean("enable_thinking"))
            assertEquals(false, off.has("reasoning_effort"))
            assertEquals(false, off.has("thinking_budget"))

            val default = send(flash, ReasoningEffort.DEFAULT)
            assertEquals(false, default.has("enable_thinking"))
            assertEquals(false, default.has("reasoning_effort"))
            assertEquals(false, default.has("thinking_budget"))

            val budgetRequest = send(budget, ReasoningEffort.HIGH)
            assertEquals(8_192, budgetRequest.getInt("thinking_budget"))
            assertEquals(false, budgetRequest.has("reasoning_effort"))
        }
    }

    @Test
    fun budgetCatalogWithoutASwitchPreservesSiliconFlowOffButHidesCustomChatOff() {
        val catalog = """{"data":[{"id":"budget-model","supported_parameters":["thinking_budget"],
            "reasoning":{"max_budget_tokens":6000}}]}"""
        val requestBody = AtomicReference<String>()
        val response = sseChunk(JSONObject().put("content", "ok"), finishReason = "stop") + "data: [DONE]\n\n"
        withSseServer(response, onRequest = requestBody::set, catalogBody = catalog) { baseUrl ->
            val siliconFlow = OpenAiCompatibleProviderSetting(
                id = "siliconflow-fixture", name = "SiliconFlow", baseUrl = baseUrl,
                sourceType = ProviderSourceTypes.SILICONFLOW,
            )
            val customChat = siliconFlow.copy(
                id = "gateway-fixture", name = "Gateway", sourceType = ProviderSourceTypes.CUSTOM,
            )
            val customProvider = CustomProviderSetting(id = "custom-fixture", name = "Custom", baseUrl = baseUrl)

            for ((provider, expectsOff) in listOf(siliconFlow to true, customChat to false, customProvider to false)) {
                val model = runBlocking { RemoteModelFetcher.fetch(provider).getOrThrow().single() }
                val capabilities = requireNotNull(RuntimeConfigRepository.reasoningCapabilities(provider, model))
                assertEquals(provider.name, expectsOff, ReasoningEffort.OFF in capabilities.selectableEfforts)

                val request = providerRequest(baseUrl) {
                    it.copy(
                        providerSourceType = provider.sourceType, model = model.modelId,
                        reasoningCapabilities = capabilities, reasoningEffort = ReasoningEffort.HIGH,
                    )
                }
                OpenAiChatCompletionsProvider.complete(request, AgentRunController())
                val sent = JSONObject(requestBody.get())
                assertEquals(6_000, sent.getInt("thinking_budget"))
                assertEquals(false, sent.has("reasoning_effort"))
                if (expectsOff) {
                    assertTrue(sent.getBoolean("enable_thinking"))
                } else {
                    assertEquals(false, sent.has("enable_thinking"))
                }
            }

            val customResponses = customChat.copy(endpointMode = OpenAiEndpointMode.RESPONSES)
            val responsesModel = runBlocking { RemoteModelFetcher.fetch(customResponses).getOrThrow().single() }
            val responsesCapabilities = requireNotNull(RuntimeConfigRepository.reasoningCapabilities(customResponses, responsesModel))
            assertEquals(false, ReasoningEffort.OFF in responsesCapabilities.selectableEfforts)
        }
    }

    @Test
    fun completeRejectsStreamThatEndsBeforeDone() {
        val body = sseChunk(JSONObject().put("content", "partial"))

        withSseServer(body) { baseUrl ->
            val thrown = runCatching {
                OpenAiChatCompletionsProvider.complete(
                    request = providerRequest(baseUrl),
                    runController = AgentRunController()
                )
            }.exceptionOrNull()

            assertNotNull(thrown)
            assertTrue(thrown is IllegalStateException)
            assertTrue(thrown?.message.orEmpty().contains("未正常结束"))
        }
    }

    @Test
    fun completeBuildsDeepSeekThinkingRequest() {
        val requestBody = AtomicReference<String>()
        val body = buildString {
            append(sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"))
            append("data: [DONE]\n\n")
        }

        withSseServer(body, onRequest = { requestBody.set(it) }) { baseUrl ->
            OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl) {
                    it.copy(
                        providerSourceType = "deepseek",
                        model = "deepseek-v4-pro",
                        thinkingEnabled = true,
                        reasoningEffort = io.github.mangi.eta.data.model.ReasoningEffort.HIGH,
                    )
                },
                runController = AgentRunController(),
            )

            val request = JSONObject(requestBody.get())
            assertEquals("enabled", request.getJSONObject("thinking").getString("type"))
            assertEquals("high", request.getString("reasoning_effort"))
        }
    }

    @Test
    fun completeBuildsKimiPreservedThinkingRequest() {
        val requestBody = AtomicReference<String>()
        val body = buildString {
            append(sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"))
            append("data: [DONE]\n\n")
        }

        withSseServer(body, onRequest = { requestBody.set(it) }) { baseUrl ->
            OpenAiChatCompletionsProvider.complete(
                request = providerRequest(baseUrl) {
                    it.copy(
                        providerSourceType = "moonshot",
                        model = "kimi-k2.6",
                        thinkingEnabled = true,
                    )
                },
                runController = AgentRunController(),
            )

            val thinking = JSONObject(requestBody.get()).getJSONObject("thinking")
            assertEquals("enabled", thinking.getString("type"))
            assertEquals("all", thinking.getString("keep"))
        }
    }

    @Test
    fun parseUsageCapturesDeepSeekCacheMissAndCacheWriteTokens() {
        val usage = JSONObject()
            .put("prompt_cache_hit_tokens", 9_000)
            .put("prompt_cache_miss_tokens", 1_000)
            .put("cache_creation_input_tokens", 250)
            .put("completion_tokens", 120)
        val body = buildString {
            append(sseChunk(JSONObject().put("content", "ok"), finishReason = "stop"))
            append(usageChunk(usage))
            append("data: [DONE]\n\n")
        }
        withSseServer(body) { baseUrl ->
            val events = mutableListOf<ProviderEvent>()
            OpenAiChatCompletionsProvider.complete(providerRequest(baseUrl), AgentRunController(), events::add)
            val parsed = events.filterIsInstance<ProviderEvent.Usage>().single().usage
            assertEquals(10_000, parsed.inputTokens)
            assertEquals(9_000, parsed.cachedTokens)
            assertEquals(250, parsed.cacheWriteTokens)
            assertEquals(120, parsed.outputTokens)
        }
    }

    private fun providerRequest(
        baseUrl: String,
        configTransform: (AgentModelClient.ModelConfig) -> AgentModelClient.ModelConfig = { it }
    ): ProviderRequest =
        ProviderRequest(
            config = configTransform(
                AgentModelClient.ModelConfig(
                    providerSourceType = "custom",
                    baseUrl = baseUrl,
                    apiKey = "test-key",
                    model = "test-model",
                    systemPrompt = "",
                    terminalTools = true
                )
            ),
            messages = JSONArray().put(JSONObject().put("role", "user").put("content", "hi")),
            tools = JSONArray()
        )

    private fun sseChunk(delta: JSONObject?, finishReason: String? = null): String {
        val choice = JSONObject()
            .put("delta", delta ?: JSONObject.NULL)
            .put("finish_reason", finishReason ?: JSONObject.NULL)
        return "data: ${JSONObject().put("choices", JSONArray().put(choice))}\n\n"
    }

    private fun usageChunk(usage: JSONObject): String =
        "data: ${JSONObject().put("choices", JSONArray()).put("usage", usage)}\n\n"

    private fun sseErrorChunk(
        code: Int,
        message: String,
        errorType: String,
    ): String =
        "data: ${JSONObject()
            .put("error", JSONObject()
                .put("code", code)
                .put("message", message)
                .put("metadata", JSONObject().put("error_type", errorType)))
            .put("choices", JSONArray().put(
                JSONObject()
                    .put("delta", JSONObject().put("content", ""))
                    .put("finish_reason", "error")
            ))}\n\n"

    private fun withSseServer(
        body: String,
        onRequest: (String) -> Unit = {},
        writeBody: ((OutputStream) -> Unit)? = null,
        catalogBody: String? = null,
        block: (String) -> Unit
    ) {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val executor = Executors.newSingleThreadExecutor()
        server.executor = executor
        if (catalogBody != null) {
            server.createContext("/models") { exchange ->
                val bytes = catalogBody.toByteArray(Charsets.UTF_8)
                exchange.responseHeaders.add("Content-Type", "application/json")
                exchange.sendResponseHeaders(200, bytes.size.toLong())
                exchange.responseBody.use { it.write(bytes) }
            }
        }
        server.createContext("/chat/completions") { exchange ->
            onRequest(exchange.requestBody.use { input ->
                input.readBytes().toString(Charsets.UTF_8)
            })
            val bytes = body.toByteArray(Charsets.UTF_8)
            exchange.responseHeaders.add("Content-Type", "text/event-stream")
            exchange.sendResponseHeaders(200, if (writeBody == null) bytes.size.toLong() else 0)
            exchange.responseBody.use { output ->
                if (writeBody == null) output.write(bytes) else writeBody(output)
            }
        }
        server.start()
        try {
            block("http://127.0.0.1:${server.address.port}")
        } finally {
            server.stop(0)
            executor.shutdownNow()
        }
    }

    private fun JSONArray.roles(): List<String> =
        (0 until length()).map { index -> getJSONObject(index).getString("role") }
}
