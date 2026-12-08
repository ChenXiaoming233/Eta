package io.github.mangi.eta.agent.model.provider

import io.github.mangi.eta.data.model.ProviderSourceTypes
import io.github.mangi.eta.data.model.ReasoningEffort
import io.github.mangi.eta.data.model.ResponsesOffMode
import io.github.mangi.eta.data.model.isReasoningBudgetParameter
import io.github.mangi.eta.data.provider.ChatCompletionsReasoning
import io.github.mangi.eta.data.provider.ProviderSourceRegistry
import io.github.mangi.eta.data.provider.ReasoningCapabilityResolver
import kotlin.math.max
import org.json.JSONObject

internal object ProviderReasoning {
    private const val ANTHROPIC_LARGE_MAX_TOKENS = 65_536

    fun applyOpenAiCompatibleRequest(
        request: JSONObject,
        config: AgentModelClient.ModelConfig,
    ) {
        val sourceType = sourceType(config)
        if (config.reasoningCapabilities == null && !isLegacyReasoningModel(sourceType, config.model)) return

        val effort = validatedEffort(config)
        if (sourceType == ProviderSourceTypes.STEPFUN && config.reasoningCapabilities == null &&
            effort == ReasoningEffort.OFF
        ) return
        val rule = ReasoningCapabilityResolver.chatCompletionsRule(sourceType, config.model, config.reasoningCapabilities)
        if (rule != null) {
            require(rule.accepts(effort)) { "${config.model} 不支持 ${effort.displayName} thinking effort" }
        }
        if (effort == ReasoningEffort.DEFAULT) {
            if (rule == ChatCompletionsReasoning.THINKING_TOGGLE_KEEP_ALL && !request.has("thinking")) {
                applyThinkingToggle(request, effort, keepAll = true)
            }
            return
        }
        val hadEnableThinkingFalse = request.opt("enable_thinking") == false
        if (effort == ReasoningEffort.OFF) {
            if (request.opt("enable_thinking") == true) request.remove("enable_thinking")
        } else if (hadEnableThinkingFalse) {
            request.remove("enable_thinking")
        }
        when (rule) {
            ChatCompletionsReasoning.NAMED,
            ChatCompletionsReasoning.KIMI_K3,
            ChatCompletionsReasoning.STEP_LOW_HIGH,
            ChatCompletionsReasoning.STEP_LOW_MEDIUM_HIGH -> applyNamedReasoningEffort(request, effort)
            ChatCompletionsReasoning.DEFAULT_ONLY,
            ChatCompletionsReasoning.MANDATORY_DEFAULT_ONLY, null -> return
            ChatCompletionsReasoning.THINKING_TOGGLE,
            ChatCompletionsReasoning.THINKING_TOGGLE_KEEP_ALL -> applyThinkingToggle(request, effort)
            ChatCompletionsReasoning.QWEN_BUDGET -> applyQwenBudget(request, config, effort)
            ChatCompletionsReasoning.QWEN_NAMED -> {
                request.remove("thinking_budget")
                applyNamedReasoningEffort(request, effort)
            }
            ChatCompletionsReasoning.DEEPSEEK -> applyDeepSeek(request, effort)
            ChatCompletionsReasoning.SILICONFLOW_NAMED -> applySiliconFlow(request, config, effort, usesNamedEffort = true)
            ChatCompletionsReasoning.SILICONFLOW_BUDGET -> applySiliconFlow(request, config, effort, usesNamedEffort = false)
            ChatCompletionsReasoning.OPENROUTER -> applyOpenRouter(request, effort)
            ChatCompletionsReasoning.CUSTOM,
            ChatCompletionsReasoning.CUSTOM_THINKING_SWITCH -> applyCustom(
                request, config, effort, hadEnableThinkingFalse,
                supportsEnableThinking = rule == ChatCompletionsReasoning.CUSTOM_THINKING_SWITCH,
            )
        }
    }

    fun applyResponsesRequest(
        request: JSONObject,
        config: AgentModelClient.ModelConfig,
    ) {
        val capabilities = config.reasoningCapabilities ?: return
        val mode = capabilities.responsesOffMode
        val effort = config.effectiveReasoningEffort
        if (effort == ReasoningEffort.OFF) {
            if (mode == ResponsesOffMode.UNKNOWN || mode == ResponsesOffMode.UNSUPPORTED) {
                throw AgentModelFailure.responsesOffRejected()
            }
            if (mode != ResponsesOffMode.LEGACY_NONE) validatedEffort(config)
            if (mode != null) {
                request.remove("enable_thinking")
                request.remove("reasoning_effort")
            }
            if (mode == ResponsesOffMode.ENABLE_THINKING) {
                request.remove("reasoning")
                request.put("enable_thinking", false)
            } else {
                request.put("reasoning", JSONObject().put("effort", "none"))
            }
            return
        }
        validatedEffort(config)
        request.put("reasoning", JSONObject().apply {
            put("summary", "auto")
            if (effort != ReasoningEffort.DEFAULT) put("effort", effort.wireValue)
        })
    }

    fun applyAnthropicRequest(
        request: JSONObject,
        config: AgentModelClient.ModelConfig,
    ) {
        val effort = validatedEffort(config)
        if (effort == ReasoningEffort.DEFAULT) return
        if (effort == ReasoningEffort.OFF) {
            request.put("thinking", JSONObject().put("type", "disabled"))
            request.optJSONObject("output_config")?.let { outputConfig ->
                outputConfig.remove("effort")
                if (outputConfig.length() == 0) request.remove("output_config")
            }
            return
        }
        require(effort != ReasoningEffort.MINIMAL) {
            "Anthropic 不支持 Minimal thinking effort"
        }
        request.put(
            "thinking",
            JSONObject()
                .put("type", "adaptive")
                .put("display", "summarized")
        )
        val outputConfig = request.optJSONObject("output_config") ?: JSONObject()
        outputConfig.put("effort", effort.wireValue)
        request.put("output_config", outputConfig)
        if (effort == ReasoningEffort.XHIGH || effort == ReasoningEffort.MAX) {
            request.put("max_tokens", max(request.optInt("max_tokens", 0), ANTHROPIC_LARGE_MAX_TOKENS))
        }
    }

    private fun applyQwenBudget(
        request: JSONObject,
        config: AgentModelClient.ModelConfig,
        effort: ReasoningEffort,
    ) {
        if (effort == ReasoningEffort.OFF) {
            request.put("enable_thinking", false)
            request.remove("thinking_budget")
            return
        }
        val requestedBudget = when (effort) {
            ReasoningEffort.LOW -> 4_096
            ReasoningEffort.MEDIUM -> 16_384
            ReasoningEffort.HIGH -> 32_768
            ReasoningEffort.XHIGH -> 65_536
            ReasoningEffort.MAX -> config.reasoningCapabilities?.maxBudgetTokens ?: 65_536
            ReasoningEffort.MINIMAL,
            ReasoningEffort.OFF,
            ReasoningEffort.DEFAULT -> return
        }
        request.put("enable_thinking", true)
        request.put("thinking_budget", clampBudgetToCompletionLimit(request, requestedBudget))
    }

    private fun clampBudgetToCompletionLimit(request: JSONObject, requestedBudget: Int): Int {
        if (!request.has("max_completion_tokens") || request.isNull("max_completion_tokens")) {
            return requestedBudget
        }
        val completionLimit = request.optInt("max_completion_tokens", requestedBudget)
        if (completionLimit <= 0) return requestedBudget
        val answerReserve = max(2_048, completionLimit / 8)
        return requestedBudget.coerceAtMost((completionLimit - answerReserve).coerceAtLeast(1))
    }

    private fun applySiliconFlow(
        request: JSONObject,
        config: AgentModelClient.ModelConfig,
        effort: ReasoningEffort,
        usesNamedEffort: Boolean,
    ) {
        if (effort == ReasoningEffort.OFF) {
            request.put("enable_thinking", false)
            request.remove("thinking_budget")
            if (usesNamedEffort) request.remove("reasoning_effort")
            return
        }
        if (usesNamedEffort) {
            request.put("enable_thinking", true)
            request.remove("thinking_budget")
            applyNamedReasoningEffort(request, ReasoningCapabilityResolver.siliconFlowNamedEffort(effort))
            return
        }
        val budget = (budgetForEffort(effort) ?: return)
            .coerceAtMost(config.reasoningCapabilities?.maxBudgetTokens ?: 32_768)
        if (config.reasoningCapabilities?.canDisable == true) {
            request.put("enable_thinking", true)
        }
        request.put("thinking_budget", budget)
    }

    private fun budgetForEffort(effort: ReasoningEffort): Int? = when (effort) {
        ReasoningEffort.MINIMAL -> 128
        ReasoningEffort.LOW -> 1_024
        ReasoningEffort.MEDIUM -> 4_096
        ReasoningEffort.HIGH -> 8_192
        ReasoningEffort.XHIGH -> 16_384
        ReasoningEffort.MAX -> 32_768
        ReasoningEffort.OFF, ReasoningEffort.DEFAULT -> null
    }

    private fun applyDeepSeek(request: JSONObject, effort: ReasoningEffort) {
        applyThinkingToggle(request, effort)
        if (effort != ReasoningEffort.OFF) {
            val providerEffort = when (effort) {
                ReasoningEffort.LOW -> ReasoningEffort.LOW
                ReasoningEffort.MEDIUM,
                ReasoningEffort.HIGH -> ReasoningEffort.HIGH
                ReasoningEffort.XHIGH,
                ReasoningEffort.MAX -> ReasoningEffort.MAX
                ReasoningEffort.MINIMAL,
                ReasoningEffort.DEFAULT,
                ReasoningEffort.OFF -> return
            }
            request.put("reasoning_effort", providerEffort.wireValue)
        } else {
            request.remove("reasoning_effort")
        }
    }

    private fun applyThinkingToggle(
        request: JSONObject,
        effort: ReasoningEffort,
        keepAll: Boolean = false,
    ) {
        val enabled = effort != ReasoningEffort.OFF
        val thinking = JSONObject().put("type", if (enabled) "enabled" else "disabled")
        if (enabled && keepAll) thinking.put("keep", "all")
        request.put("thinking", thinking)
    }

    private fun applyOpenRouter(request: JSONObject, effort: ReasoningEffort) {
        val reasoning = request.optJSONObject("reasoning") ?: JSONObject()
        reasoning.put("effort", if (effort == ReasoningEffort.OFF) "none" else effort.wireValue)
        request.put("reasoning", reasoning)
    }

    private fun applyCustom(
        request: JSONObject,
        config: AgentModelClient.ModelConfig,
        effort: ReasoningEffort,
        hadEnableThinkingFalse: Boolean,
        supportsEnableThinking: Boolean,
    ) {
        val capabilities = config.reasoningCapabilities
        val budgetParameter = capabilities?.budgetParameter?.takeIf(::isReasoningBudgetParameter)
        budgetParameter?.let { request.remove(it) }
        if (effort == ReasoningEffort.OFF) {
            if (supportsEnableThinking) {
                request.put("enable_thinking", false)
                request.remove("reasoning_effort")
            } else {
                applyNamedReasoningEffort(request, effort)
            }
            return
        }
        if (supportsEnableThinking && (hadEnableThinkingFalse || capabilities?.defaultEnabled == false)) {
            request.put("enable_thinking", true)
        }
        if (budgetParameter != null && capabilities.supportsNamedEffort != true) {
            val budget = budgetForEffort(effort) ?: return
            val cappedBudget = budget.coerceAtMost(capabilities.maxBudgetTokens ?: budget)
            request.remove("reasoning_effort")
            request.put(budgetParameter, clampBudgetToCompletionLimit(request, cappedBudget))
        } else {
            applyNamedReasoningEffort(request, effort)
        }
    }

    private fun applyNamedReasoningEffort(request: JSONObject, effort: ReasoningEffort) {
        request.put("reasoning_effort", if (effort == ReasoningEffort.OFF) "none" else effort.wireValue)
    }

    private fun validatedEffort(config: AgentModelClient.ModelConfig): ReasoningEffort {
        val effort = config.effectiveReasoningEffort
        val capabilities = config.reasoningCapabilities ?: return effort
        require(effort in capabilities.selectableEfforts) {
            "当前模型不支持 ${effort.displayName} thinking effort"
        }
        require(!capabilities.mandatory || effort != ReasoningEffort.OFF) {
            "当前模型强制启用思考，不能选择 Off"
        }
        return effort
    }

    private fun sourceType(config: AgentModelClient.ModelConfig): String =
        ProviderSourceRegistry.resolve(
            providerId = config.providerId,
            sourceType = config.providerSourceType,
            baseUrl = config.baseUrl,
            providerType = config.providerType,
        )

    private fun isLegacyReasoningModel(sourceType: String, modelId: String): Boolean {
        val model = modelId.trim().lowercase()
        return when (sourceType) {
            ProviderSourceTypes.OPENAI ->
                model.startsWith("gpt-5") || model.startsWith("gpt-6") || model.startsWith("o")
            ProviderSourceTypes.ANTHROPIC -> model.startsWith("claude-")
            ProviderSourceTypes.BAILIAN ->
                model.startsWith("qwen3.7-") ||
                    model.startsWith("qwen3.8-") ||
                    model.startsWith("kimi-") ||
                    "deepseek" in model
            ProviderSourceTypes.DEEPSEEK -> true
            ProviderSourceTypes.MOONSHOT -> model.startsWith("kimi-")
            ProviderSourceTypes.MIMO -> model.startsWith("mimo-v2.5") || model.startsWith("mimo-v2.6")
            ProviderSourceTypes.STEPFUN ->
                model == "step-5-preview" ||
                    model == "step-3.7-flash" ||
                    model.startsWith("step-3.5-flash-2603")
            ProviderSourceTypes.OPENROUTER -> true
            ProviderSourceTypes.MINIMAX,
            ProviderSourceTypes.SILICONFLOW,
            ProviderSourceTypes.CUSTOM -> false
            else -> false
        }
    }
}
