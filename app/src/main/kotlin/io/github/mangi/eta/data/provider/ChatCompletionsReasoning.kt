package io.github.mangi.eta.data.provider

import io.github.mangi.eta.data.model.ModelReasoningCapabilities
import io.github.mangi.eta.data.model.ReasoningEffort
import io.github.mangi.eta.data.model.ReasoningEffort.DEFAULT
import io.github.mangi.eta.data.model.ReasoningEffort.HIGH
import io.github.mangi.eta.data.model.ReasoningEffort.LOW
import io.github.mangi.eta.data.model.ReasoningEffort.MAX
import io.github.mangi.eta.data.model.ReasoningEffort.MEDIUM
import io.github.mangi.eta.data.model.ReasoningEffort.MINIMAL
import io.github.mangi.eta.data.model.ReasoningEffort.OFF

internal enum class ChatCompletionsReasoning(
    private val acceptedEfforts: Set<ReasoningEffort>? = null,
    val requiresModelReasoning: Boolean = false,
) {
    NAMED,
    OPENROUTER,
    CUSTOM,
    CUSTOM_THINKING_SWITCH,
    KIMI_K3(setOf(LOW, HIGH, MAX), requiresModelReasoning = true),
    DEFAULT_ONLY(emptySet()),
    MANDATORY_DEFAULT_ONLY(emptySet(), requiresModelReasoning = true),
    THINKING_TOGGLE(setOf(OFF)),
    THINKING_TOGGLE_KEEP_ALL(setOf(OFF)),
    STEP_LOW_HIGH(setOf(LOW, HIGH)),
    STEP_LOW_MEDIUM_HIGH(setOf(LOW, MEDIUM, HIGH)),
    DEEPSEEK(ReasoningEffort.entries.toSet() - MINIMAL),
    QWEN_BUDGET(ReasoningEffort.entries.toSet() - MINIMAL),
    QWEN_NAMED,
    SILICONFLOW_NAMED,
    SILICONFLOW_BUDGET,
    ;

    fun accepts(effort: ReasoningEffort): Boolean =
        effort == DEFAULT || acceptedEfforts?.contains(effort) != false

    fun constrain(capabilities: ModelReasoningCapabilities): ModelReasoningCapabilities {
        if (acceptedEfforts == null) return capabilities
        val acceptsOff = accepts(OFF)
        val canDisable = !capabilities.mandatory && capabilities.canDisable && acceptsOff
        return capabilities.copy(
            supportedEfforts = capabilities.supportedEfforts.filter(::accepts),
            defaultEffort = capabilities.defaultEffort?.takeIf { accepts(it) && (it != OFF || canDisable) },
            mandatory = capabilities.mandatory || !acceptsOff,
            canDisable = canDisable,
        )
    }
}
