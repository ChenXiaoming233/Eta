package io.github.mangi.eta.data.repository.catalog

import com.sun.net.httpserver.HttpServer
import io.github.mangi.eta.agent.model.provider.openai.OpenAiChatCompletionsProvider
import io.github.mangi.eta.agent.model.provider.openai.OpenAiResponsesProvider
import io.github.mangi.eta.data.db.ProviderWithModels
import io.github.mangi.eta.data.db.toDomain
import io.github.mangi.eta.data.db.toEntity
import io.github.mangi.eta.data.db.toModelEntities
import io.github.mangi.eta.data.model.OpenAiCompatibleProviderSetting
import io.github.mangi.eta.data.model.OpenAiEndpointMode
import io.github.mangi.eta.data.model.ReasoningEffort
import io.github.mangi.eta.data.model.ResponsesOffMode
import io.github.mangi.eta.agent.model.provider.AgentModelClient
import io.github.mangi.eta.data.provider.BuiltinProviders
import io.github.mangi.eta.data.repository.RuntimeConfigRepository
import java.net.InetSocketAddress
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test

class OpenAiEndpointReasoningTest {
    @Test
    fun sharedCatalogThinkingSwitchDoesNotOfferOffOnCustomResponses() {
        val model = RemoteModelFetcher.parseOpenAiModels(
            """{"data":[{"id":"gateway-model","supported_parameters":["enable_thinking"]}]}""",
        ) { null }.single()
        val provider = OpenAiCompatibleProviderSetting(
            id = "custom-gateway",
            name = "Custom gateway",
            baseUrl = "https://example.invalid/v1",
            endpointMode = OpenAiEndpointMode.RESPONSES,
        )

        val chat = provider.copy(endpointMode = OpenAiEndpointMode.CHAT_COMPLETIONS)
        assertEquals(
            listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT),
            RuntimeConfigRepository.reasoningCapabilities(chat, model)?.selectableEfforts,
        )
        assertEquals(
            listOf(ReasoningEffort.DEFAULT),
            RuntimeConfigRepository.reasoningCapabilities(provider, model)?.selectableEfforts,
        )
        val config = RuntimeConfigRepository.buildRuntimeConfig(provider, model)
        val legacy = requireNotNull(config.reasoningCapabilities).forSavedResponsesOff()
        assertEquals(ReasoningEffort.DEFAULT, legacy.normalize(ReasoningEffort.OFF))
        assertEquals(ReasoningEffort.OFF, legacy.normalizeConversationEffort(ReasoningEffort.OFF))
        val legacyRequest = offRequest(config.copy(reasoningCapabilities = legacy))
        assertEquals("none", legacyRequest.getJSONObject("reasoning").getString("effort"))
        assertFalse(legacyRequest.has("enable_thinking"))

        for (mode in listOf(ResponsesOffMode.ENABLE_THINKING, ResponsesOffMode.EFFORT_NONE)) {
            val configuredModel = model.copy(reasoningCapabilitiesOverride = legacy.copy(responsesOffMode = mode))
            val configured = RuntimeConfigRepository.buildRuntimeConfig(provider, configuredModel)
            assertEquals(listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT), configured.reasoningCapabilities?.selectableEfforts)
            val request = offRequest(configured)
            assertFalse(request.has("reasoning_effort"))
            if (mode == ResponsesOffMode.ENABLE_THINKING) {
                assertFalse(request.getBoolean("enable_thinking"))
                assertFalse(request.has("reasoning"))
            } else {
                assertEquals("none", request.getJSONObject("reasoning").getString("effort"))
                assertFalse(request.has("enable_thinking"))
            }
        }
    }

    private fun offRequest(config: AgentModelClient.ModelConfig): JSONObject =
        OpenAiResponsesProvider.buildRequestJson(
            config.copy(reasoningEffort = ReasoningEffort.OFF,
                extraBodyJson = """{"enable_thinking":true,"reasoning":{"effort":"high"},"reasoning_effort":"high"}"""),
            JSONArray(), JSONArray(),
        )

    @Test
    fun importedEffortsFollowTheCurrentEndpointAfterSavingTheCatalog() = runBlocking {
        val modelId = "deepseek-v4-flash"
        val catalog = """{"data":[{"id":"$modelId","reasoning":{
            "supported_efforts":["minimal","high"],"default_effort":"minimal"
        }}]}""".toByteArray()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/v1/models") { exchange ->
            exchange.sendResponseHeaders(200, catalog.size.toLong())
            exchange.responseBody.use { it.write(catalog) }
        }
        server.start()
        val provider = OpenAiCompatibleProviderSetting(
            id = BuiltinProviders.DEEPSEEK_ID,
            name = "DeepSeek gateway",
            baseUrl = "http://127.0.0.1:${server.address.port}/v1",
            endpointMode = OpenAiEndpointMode.CHAT_COMPLETIONS,
        )
        val fetched = try {
            RemoteModelFetcher.fetchCatalog(provider).getOrThrow().models
        } finally {
            server.stop(0)
        }
        val imported = reconcileRemoteModels(
            existing = emptyList(),
            fetched = fetched,
            adoptedModelIds = setOf(modelId),
            authMode = provider.authMode,
        ).models
        val saved = ProviderWithModels(provider.toEntity(), provider.copy(models = imported).toModelEntities())
        val messages = JSONArray()
        val tools = JSONArray()

        val chat = saved.toDomain()
        val chatConfig = RuntimeConfigRepository.buildRuntimeConfig(chat, chat.models.single())
        val chatEfforts = listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT, ReasoningEffort.HIGH)
        assertEquals(chatEfforts, chatConfig.reasoningCapabilities?.selectableEfforts)
        assertNull(chatConfig.reasoningCapabilities?.defaultEffort)
        val chatRequest = OpenAiChatCompletionsProvider.buildRequestJson(
            chatConfig.copy(reasoningEffort = ReasoningEffort.HIGH), messages, tools,
        )
        assertEquals("high", chatRequest.getString("reasoning_effort"))

        val responses = saved.copy(provider = saved.provider.copy(endpointMode = OpenAiEndpointMode.RESPONSES)).toDomain()
        val responsesConfig = RuntimeConfigRepository.buildRuntimeConfig(responses, responses.models.single())
        assertEquals(
            listOf(ReasoningEffort.OFF, ReasoningEffort.DEFAULT, ReasoningEffort.MINIMAL, ReasoningEffort.HIGH),
            responsesConfig.reasoningCapabilities?.selectableEfforts,
        )
        assertEquals(ReasoningEffort.MINIMAL, responsesConfig.reasoningCapabilities?.defaultEffort)
        val responsesRequest = OpenAiResponsesProvider.buildRequestJson(
            responsesConfig.copy(reasoningEffort = ReasoningEffort.MINIMAL), messages, tools,
        )
        assertEquals("minimal", responsesRequest.getJSONObject("reasoning").getString("effort"))
        assertFalse(responsesRequest.has("reasoning_effort"))

        val backToChat = (responses as OpenAiCompatibleProviderSetting).copy(endpointMode = OpenAiEndpointMode.CHAT_COMPLETIONS)
        assertEquals(chatEfforts, RuntimeConfigRepository.reasoningCapabilities(backToChat, backToChat.models.single())?.selectableEfforts)
    }
}
