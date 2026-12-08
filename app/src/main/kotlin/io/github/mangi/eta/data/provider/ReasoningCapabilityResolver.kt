package io.github.mangi.eta.data.provider

import io.github.mangi.eta.data.model.Model
import io.github.mangi.eta.data.model.ModelReasoningCapabilities
import io.github.mangi.eta.data.model.OpenAiEndpointMode
import io.github.mangi.eta.data.model.ProviderSetting
import io.github.mangi.eta.data.model.ProviderSourceTypes
import io.github.mangi.eta.data.model.ReasoningEffort
import io.github.mangi.eta.data.model.openAiEndpointMode

internal object ReasoningCapabilityResolver {
    private val lowToMax = listOf(
        ReasoningEffort.LOW,
        ReasoningEffort.MEDIUM,
        ReasoningEffort.HIGH,
        ReasoningEffort.XHIGH,
        ReasoningEffort.MAX,
    )
    private val lowToXHigh = listOf(
        ReasoningEffort.LOW,
        ReasoningEffort.MEDIUM,
        ReasoningEffort.HIGH,
        ReasoningEffort.XHIGH,
    )
    private val siliconFlowNamedEffortModels = setOf(
        "pro/deepseek-ai/deepseek-v4",
        "deepseek-ai/deepseek-v4-flash",
        "pro/zai-org/glm-5.2",
    )

    fun usesSiliconFlowNamedEffort(modelId: String): Boolean =
        modelId.trim().lowercase() in siliconFlowNamedEffortModels

    fun siliconFlowNamedEffort(effort: ReasoningEffort): ReasoningEffort = when (effort) {
        ReasoningEffort.OFF, ReasoningEffort.DEFAULT -> effort
        ReasoningEffort.XHIGH, ReasoningEffort.MAX -> ReasoningEffort.MAX
        else -> ReasoningEffort.HIGH
    }

    fun chatCompletionsRule(
        provider: ProviderSetting,
        modelId: String,
        capabilities: ModelReasoningCapabilities? = null,
    ): ChatCompletionsReasoning? {
        val endpoint = ProviderConnectionProfile.forAuthMode(provider.authMode)?.endpointMode
            ?: provider.openAiEndpointMode
            ?: return null
        if (endpoint == OpenAiEndpointMode.RESPONSES) return null
        return chatCompletionsRule(ProviderSourceRegistry.resolve(provider), modelId, capabilities)
    }

    fun chatCompletionsRule(
        sourceType: String,
        modelId: String,
        capabilities: ModelReasoningCapabilities?,
    ): ChatCompletionsReasoning? {
        val model = modelId.trim().lowercase()
        return when (sourceType) {
            ProviderSourceTypes.MOONSHOT, ProviderSourceTypes.BAILIAN -> when {
                model.startsWith("kimi-k2.7-code") -> ChatCompletionsReasoning.MANDATORY_DEFAULT_ONLY
                model.startsWith("kimi-k2.6") -> ChatCompletionsReasoning.THINKING_TOGGLE_KEEP_ALL
                model.startsWith("kimi-k2.5") -> ChatCompletionsReasoning.THINKING_TOGGLE
                sourceType == ProviderSourceTypes.MOONSHOT && model.startsWith("kimi-k3") ->
                    ChatCompletionsReasoning.KIMI_K3
                sourceType == ProviderSourceTypes.BAILIAN && model.startsWith("qwen3.7-") ->
                    ChatCompletionsReasoning.QWEN_BUDGET
                sourceType == ProviderSourceTypes.BAILIAN && model.startsWith("qwen3.8-") ->
                    ChatCompletionsReasoning.QWEN_NAMED
                else -> ChatCompletionsReasoning.NAMED
            }
            ProviderSourceTypes.MIMO -> ChatCompletionsReasoning.THINKING_TOGGLE
            ProviderSourceTypes.MINIMAX -> ChatCompletionsReasoning.DEFAULT_ONLY
            ProviderSourceTypes.STEPFUN -> if (model == "step-5-preview" || model == "step-3.7-flash") {
                ChatCompletionsReasoning.STEP_LOW_MEDIUM_HIGH
            } else {
                ChatCompletionsReasoning.STEP_LOW_HIGH
            }
            ProviderSourceTypes.DEEPSEEK -> ChatCompletionsReasoning.DEEPSEEK
            ProviderSourceTypes.SILICONFLOW -> if (usesSiliconFlowNamedEffort(model)) {
                ChatCompletionsReasoning.SILICONFLOW_NAMED
            } else {
                ChatCompletionsReasoning.SILICONFLOW_BUDGET
            }
            ProviderSourceTypes.OPENROUTER -> ChatCompletionsReasoning.OPENROUTER
            ProviderSourceTypes.CUSTOM -> if (capabilities?.supportsEnableThinking == true) {
                ChatCompletionsReasoning.CUSTOM_THINKING_SWITCH
            } else {
                ChatCompletionsReasoning.CUSTOM
            }
            ProviderSourceTypes.OPENAI, ProviderSourceTypes.XAI -> ChatCompletionsReasoning.NAMED
            else -> null
        }
    }

    fun resolve(
        sourceType: String,
        model: Model,
        inferExactCatalogModel: Boolean = false,
        chatCompletionsRule: ChatCompletionsReasoning? = null,
    ): ModelReasoningCapabilities? {
        val capabilities = model.effectiveReasoningCapabilities
        if (chatCompletionsRule?.requiresModelReasoning == true) {
            return capabilities ?: model.reasoningCapabilities ?: catalogCapabilities(sourceType, model.modelId)
        }
        if (model.effectiveReasoning == false) return null
        if (sourceType == ProviderSourceTypes.SILICONFLOW && usesSiliconFlowNamedEffort(model.modelId)) {
            val declared = capabilities ?: ModelReasoningCapabilities()
            val efforts = declared.supportedEfforts.ifEmpty {
                if (model.reasoningOverride == true) emptyList()
                else listOf(ReasoningEffort.HIGH, ReasoningEffort.MAX)
            }
            return declared.copy(
                supportedEfforts = efforts.map(::siliconFlowNamedEffort).distinct(),
                defaultEffort = declared.defaultEffort?.let(::siliconFlowNamedEffort),
                supportsBudget = false,
                maxBudgetTokens = null,
            )
        }
        val automaticChatFallback = if (sourceType == ProviderSourceTypes.BAILIAN &&
            chatCompletionsRule == ChatCompletionsReasoning.THINKING_TOGGLE && model.reasoningOverride == null
        ) capabilities(emptyList(), canDisable = true) else null
        if (capabilities != null) {
            return if (automaticChatFallback != null && !capabilities.mandatory) {
                capabilities.copy(canDisable = true)
            } else capabilities
        }
        if (model.effectiveReasoning != true) {
            return if (inferExactCatalogModel) catalogCapabilities(sourceType, model.modelId) else null
        }
        return knownCapabilities(sourceType, model.modelId)
            ?: automaticChatFallback
            ?: ModelReasoningCapabilities(
                defaultEnabled = true,
                mandatory = false,
                canDisable = false,
            )
    }

    fun knownCapabilities(
        sourceType: String,
        modelId: String,
    ): ModelReasoningCapabilities? =
        catalogCapabilities(sourceType, modelId)
            ?: familyCapabilities(sourceType, modelId)

    fun catalogCapabilities(
        sourceType: String,
        modelId: String,
    ): ModelReasoningCapabilities? {
        val model = modelId.trim().lowercase()
        return when (sourceType) {
            ProviderSourceTypes.OPENAI -> when {
                model == "gpt-6-astra" -> capabilities(lowToMax, mandatory = true)
                model == "gpt-6.1-sol" -> capabilities(
                    lowToMax, mandatory = true, defaultEffort = ReasoningEffort.MEDIUM,
                )
                model == "gpt-6-sol" || model == "gpt-6-luna" -> capabilities(
                    lowToMax,
                    canDisable = true,
                    defaultEffort = ReasoningEffort.MEDIUM,
                )
                model == "gpt-5.6" || model in setOf(
                    "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
                ) -> capabilities(
                    lowToMax,
                    canDisable = true,
                    defaultEffort = ReasoningEffort.MEDIUM,
                )
                model == "gpt-5.5" ->
                    capabilities(
                        lowToXHigh,
                        canDisable = true,
                        defaultEffort = ReasoningEffort.MEDIUM,
                    )
                else -> null
            }

            ProviderSourceTypes.GEMINI -> GeminiModelCapabilities.reasoningCapabilities(model)

            ProviderSourceTypes.ANTHROPIC -> when (model) {
                "claude-fable-5", "claude-fable-5-1" ->
                    capabilities(
                        lowToMax,
                        mandatory = true,
                        defaultEffort = ReasoningEffort.HIGH,
                    )
                "claude-opus-5-5" ->
                    capabilities(
                        lowToMax,
                        mandatory = true,
                        defaultEffort = ReasoningEffort.MEDIUM,
                    )
                "claude-opus-4-8", "claude-sonnet-5" ->
                    capabilities(
                        lowToMax,
                        canDisable = true,
                        defaultEffort = ReasoningEffort.HIGH,
                    )
                else -> null
            }

            ProviderSourceTypes.BAILIAN -> when {
                model.startsWith("qwen3.8-") -> capabilities(
                    supported = listOf(
                        ReasoningEffort.LOW,
                        ReasoningEffort.MEDIUM,
                        ReasoningEffort.XHIGH,
                    ),
                    canDisable = true,
                    defaultEffort = ReasoningEffort.XHIGH,
                )
                model.startsWith("qwen3.7-") -> capabilities(
                    supported = lowToMax,
                    canDisable = true,
                    supportsBudget = true,
                    maxBudgetTokens = 262_144,
                    defaultEffort = ReasoningEffort.MAX,
                )
                model == "deepseek-v4.1-flash" -> capabilities(
                    supported = listOf(ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX),
                    canDisable = true,
                    defaultEffort = ReasoningEffort.HIGH,
                )
                model == "kimi-k3" -> capabilities(
                    supported = listOf(ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX),
                    mandatory = true,
                    defaultEffort = ReasoningEffort.MAX,
                )
                model.startsWith("kimi-k2.7-code") -> mandatoryDefault()
                model.startsWith("kimi-k2.6") -> capabilities(emptyList(), canDisable = true)
                else -> null
            }

            ProviderSourceTypes.DEEPSEEK -> when {
                model == "deepseek-flash" ->
                    capabilities(
                        listOf(ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX),
                        canDisable = true,
                        defaultEffort = ReasoningEffort.HIGH,
                    )
                model.startsWith("deepseek-v4-flash") ->
                    capabilities(
                        listOf(ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX),
                        canDisable = true,
                        defaultEffort = ReasoningEffort.HIGH,
                    )
                model.startsWith("deepseek-v4-pro") ->
                    capabilities(
                        listOf(ReasoningEffort.HIGH, ReasoningEffort.MAX),
                        canDisable = true,
                        defaultEffort = ReasoningEffort.HIGH,
                    )
                else -> null
            }

            ProviderSourceTypes.MOONSHOT -> when {
                model.startsWith("kimi-k3") -> capabilities(
                    supported = listOf(ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX),
                    mandatory = true,
                    defaultEffort = ReasoningEffort.MAX,
                )
                model.startsWith("kimi-k2.7-code") -> mandatoryDefault()
                model.startsWith("kimi-k2.6") || model.startsWith("kimi-k2.5") ->
                    capabilities(emptyList(), canDisable = true)
                else -> null
            }

            ProviderSourceTypes.MIMO -> when {
                model.startsWith("mimo-v2.5") || model.startsWith("mimo-v2.6") ->
                    capabilities(emptyList(), canDisable = true)
                else -> null
            }

            ProviderSourceTypes.MINIMAX -> mandatoryDefault()
            ProviderSourceTypes.STEPFUN -> when {
                model == "step-5-preview" || model == "step-3.7-flash" -> capabilities(
                    listOf(ReasoningEffort.LOW, ReasoningEffort.MEDIUM, ReasoningEffort.HIGH),
                    mandatory = true,
                    defaultEffort = ReasoningEffort.MEDIUM,
                )
                model.startsWith("step-3.5-flash-2603") -> capabilities(
                    listOf(ReasoningEffort.LOW, ReasoningEffort.HIGH),
                    mandatory = true,
                )
                else -> mandatoryDefault()
            }

            else -> null
        }
    }

    private fun familyCapabilities(
        sourceType: String,
        modelId: String,
    ): ModelReasoningCapabilities? {
        val model = modelId.trim().lowercase()
        return when (sourceType) {
            ProviderSourceTypes.BAILIAN -> when {
                model.startsWith("qwen3.7-") -> catalogCapabilities(sourceType, model)
                model.startsWith("qwen3.8-") -> catalogCapabilities(sourceType, model)
                model == "deepseek-v4.1-flash" -> catalogCapabilities(sourceType, model)
                model == "kimi-k3" -> catalogCapabilities(sourceType, model)
                "deepseek" in model -> capabilities(
                    listOf(ReasoningEffort.HIGH, ReasoningEffort.MAX),
                    canDisable = true,
                    defaultEffort = ReasoningEffort.HIGH,
                )
                model.startsWith("kimi-k3") -> capabilities(
                    listOf(ReasoningEffort.MAX),
                    mandatory = true,
                    defaultEffort = ReasoningEffort.MAX,
                )
                model.startsWith("kimi-k2.7-code") -> mandatoryDefault()
                model.startsWith("kimi-k2.6") -> capabilities(emptyList(), canDisable = true)
                else -> null
            }

            ProviderSourceTypes.DEEPSEEK,
            ProviderSourceTypes.MOONSHOT,
            ProviderSourceTypes.MIMO,
            ProviderSourceTypes.MINIMAX,
            ProviderSourceTypes.STEPFUN -> catalogCapabilities(sourceType, model)

            else -> null
        }
    }

    private fun mandatoryDefault() = ModelReasoningCapabilities(
        defaultEnabled = true,
        mandatory = true,
    )

    private fun capabilities(
        supported: List<ReasoningEffort>,
        canDisable: Boolean = false,
        mandatory: Boolean = false,
        supportsBudget: Boolean = false,
        maxBudgetTokens: Int? = null,
        defaultEffort: ReasoningEffort? = null,
    ) = ModelReasoningCapabilities(
        supportedEfforts = supported,
        defaultEffort = defaultEffort,
        defaultEnabled = true,
        mandatory = mandatory,
        canDisable = canDisable,
        supportsBudget = supportsBudget,
        maxBudgetTokens = maxBudgetTokens,
    )
}
