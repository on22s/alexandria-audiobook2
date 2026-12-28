# Persona and Voice Design prompt presets

**Setup** > **Prompt Studio** > **Persona and voice design prompts** holds the prompts that write character personas. Two preset lists save them:

| Preset list | Prompts it saves | Used by |
|---|---|---|
| **Persona prompt preset** | **Persona System Prompt** and **Persona User Prompt Template** | Basic mode uses both. Advanced mode uses the system prompt. |
| **Voice Design prompt preset** | **Voice Design System Prompt** and **Persona Advanced Compilation Prompt** | Advanced mode, when it writes the final voice description. |

## The SYSTEM message in advanced mode

Advanced mode sends one SYSTEM message with each request that writes the final voice description. Alexandria builds the message from the **Persona System Prompt**, a space, and the **Voice Design System Prompt**. Before this feature, the second part was fixed text in the code.

If you leave the **Voice Design System Prompt** blank, Alexandria uses the checked-in text. If you save the checked-in text without edits while the preset is **Default**, Alexandria stores no copy. A later update of the checked-in text then still applies.

## Save, change, and delete presets

- To save a preset, edit the prompts and select **Save preset and Setup**. The same name updates the preset that has it. The name `default` is reserved.
- If you edit the prompts of a saved preset and select **Save Configuration**, Alexandria updates that preset. If **Default** is selected, Alexandria saves your text as a new preset named `default (edited)`.
- When you delete a preset, Alexandria switches to **Default** and saves the checked-in prompts for the next run.
- **Reset to Defaults** puts the checked-in prompts on the form and keeps your presets. Select **Save Configuration** to keep the result.

## Checks when you save

Alexandria checks new and edited text. It never checks text that is already in `config.json` again, so an old prompt cannot block a save.

- A single brace must belong to a supported placeholder. Write a literal brace twice: `{{` or `}}`.
- A persona preset must contain at least one of `{narrator_context}`, `{sample_lines}`, and `{ref_candidates}`. Without them, the model gets no text about the character.
- A Voice Design preset must contain `{character_ref}`.

## Configuration fields

All fields are under `prompts` in `config.json`. Older files without these fields load as before.

| Field | Meaning |
|---|---|
| `voice_design_system_prompt` | The active Voice Design system text, up to 100,000 characters. A null or blank value means the checked-in text. |
| `persona_preset`, `voice_design_preset` | The name of the selected preset. The initial value is `default`. |
| `persona_prompt_presets`, `voice_design_prompt_presets` | Up to 50 presets, each with `name`, `description`, `system_prompt`, and `user_prompt`. |

The `user_prompt` of a Voice Design preset is the **Persona Advanced Compilation Prompt**.

A persona run reads the active texts: `persona_system_prompt`, `persona_user_prompt`, `voice_design_system_prompt`, and `persona_advanced_prompt`. It does not read the preset lists. If you change `config.json` or call the API yourself, set the active texts too.
