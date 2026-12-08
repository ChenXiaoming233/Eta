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
import io.github.mangi.eta.data.provider.BuiltinProviders
import io.github.mangi.eta.data.repository.RuntimeConfigRepository
import java.net.InetSocketAddress
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test

class OpenAiEndpointReasoningTest {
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
