"""A quoted cry or thought can be a character's line inside a noun phrase (#3261)."""
import contextlib
import io
import time
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
from quotation_style import get_book_style
from tests import hypothesis_profile  # noqa: F401 - install the shared test profile
from tests.test_issue_2928_comma_quotes import get_client
import three_pass_generate as tp


MARKS = ('""', '“”')


class QuotedExclamationTests(unittest.TestCase):
    def setUp(self):
        self.params = tp.LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        self.params.auto_quote_roles = tp.get_auto_quote_policy(tp.NATIVE_AUTO_QUOTE_PLAN)

    def assert_reading(self, lead, body, tail, marks, role):
        text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
        self.assertEqual("", get_book_style(text))
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
        start = len(lead) + 1
        self.assertEqual([(start, start + len(body) + 1, role)], analysis.get("auto_quote_spans"))
        spoken = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                  {"type": "NARRATOR", "text": tail}]
        narration = [{"type": "NARRATOR", "text": text}]
        report = tp.validate_segment_for_params(text, spoken, self.params, analysis)
        if role is None:
            self.assertEqual((None, None, "auto_quote_role_undecided"),
                             tp.quote_regions_decision("auto", text, analysis, with_reason=True))
            self.assertTrue(report["passed"], report["findings"])
        else:
            self.assertFalse(report["passed"])
            self.assertIn("quote_region_misclassified", [finding["code"] for finding in report["findings"]])
        report = tp.validate_segment_for_params(text, narration, self.params, analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_auto_leaves_cries_and_thoughts_to_the_model(self):
        for lead, body, tail in (
            ("She heard the", "Help! Come quick!", "cry which burst from the doorway."),
            ("She heard the", "Help! Come quick!", "sound which burst from the doorway."),
            ("She heard the", "Help!", "cry which burst from the doorway."),
            ("She heard the", "Stop right there!", "shout from the alley."),
            ("She heard the", "Dinner is ready!", "call from downstairs."),
            ("She heard the", "Help! Come quick!", "cry he gave."),
            ("She heard the", "Oh, I am doomed!", "thought cross her mind."),
            ("The", "Oh, I am doomed!", "thought crossed her mind."),
            ("She heard the", "Oh! Mr Vane, you will never guess what has happened!",
             "which burst from the doorway before she saw who spoke."),
            ("He ignored the", "Never mind!", "exclamation and kept walking."),
            ("She heard the", "Stop right there!", "shout that woke the guards."),
            ("She heard a", "Hey!", "from the stairs."),
            ("She heard a", "Quiet, please.", "whisper from the doorway."),
            ("They heard a", "Who is there?", "scream from the alley."),
            ("She heard the", "Help!", "cries from the alley."),
            ("She heard the", "Stop right there!", "shouts of the guards."),
            ("The", "Oh, I am doomed!", "thoughts crossed her mind."),
            ("She heard the", "Oh, I am doomed!", "groan from the bed."),
            ("She heard the", "Halt!", "challenge from the sentry."),
            ("She heard the", "To arms!", "battle cry from the hill."),
            ("She heard the", "To arms!", "war cry from the hill."),
            ("She heard the", "To arms!", "rallying cry from the hill."),
            ("She heard the", "Mayday!", "distress call from the ship."),
            ("She heard the", "Halt!", "warning shout from the guard."),
            ("She heard a", "Look out!", "warning cry."),
            ("They heard the", "Look out!", "warning cries from the deck."),
            ("Tom heard the", "Man overboard!", "warning yell from the stern."),
            ("She hears the", "Help! Come quick!", "sound that came from the alley."),
            ("She overheard the", "Help! Come quick!", "sound from the hall."),
            ("He dreaded hearing the", "Danger!", "warning on the radio."),
            ("She heard the", "Help! Come quick!", "warning in the room."),
            ("Nora heard the", "Help! Come quickly!", "warning that played from the app."),
            ("Nora heard the", "Help! Come quickly!", "question that played from the app."),
            ("He answered the", "Who Are You?", "question from the crowd."),
            ("She remembered the", "Who?", "question."),
            ("He ignored the", "Help!", "call."),
            ("He answered the", "Help!", "call."),
            ("She brushed aside the", "Run!", "idea."),
            ("He ignored the", "No!", "answer."),
            ("The crowd raised the", "Charge!", "chant."),
            ("He shouted the", "Charge!", "call again."),
            ("Then the", "Help!", "cry pinned him to the wall."),
            ("The", "Fire!", "shout nailed him to the spot."),
            ("The", "Help!", "cry led to chaos."),
            ("The", "Help!", "cry set off a panic."),
            ("She pushed away the", "What if he dies?", "question that kept coming."),
            ("She saw the", "Oh, not again!", "thought cross his face."),
            ("She pushed away the", "I'm fine", "thought."),
            ("She pushed away the", "I’m fine", "thought."),
            ("She pushed away the", "I'll survive", "thought."),
            ("She pushed away the", "I've lost", "thought."),
            ("She pushed away the", "I'd better run", "thought."),
            ("She pushed away the", "I can't win", "thought."),
            ("She pushed away the", "I don't care", "thought."),
            ("She pushed away the", "I won't fail", "thought."),
            ("She pushed away the", "I didn't mean it", "thought."),
            ("She pushed away the", "I haven't finished", "thought."),
            ("She pushed away the", "He's gone", "thought."),
            ("She pushed away the", "He isn't here", "thought."),
            ("She pushed away the", "They're coming", "thought."),
            ("She pushed away the", "We're doomed", "thought."),
            ("She pushed away the", "It's over", "thought."),
            ("She pushed away the", "There is no way out", "thought."),
            ("She pushed away the", "This is the end", "thought."),
            ("She pushed away the", "What if it breaks", "thought."),
            ("She pushed away the", "What if I'm wrong", "thought."),
            ("She pushed away the", "I know him", "thought."),
            ("She pushed away the", "She lied", "thought."),
            ("She pushed away the", "You fool", "thought."),
            ("She pushed away the", "Don't look back", "thought."),
            ("Nora brushed aside the", "The door won't open", "thought."),
            ("Nora brushed aside the", "I'm fine", "idea."),
            ("They heard the", "To arms!", "battle cries."),
            ("She heard the", "Help!", "cries which burst from the alley."),
            ("She heard the", "Help!", "cry of a child."),
            ("She heard the", "Mama!", "wail rise and fall."),
            ("She heard the", "Help!", "cry, and ran."),
            ("He dreaded the", "Are you well?", "questions, always the same."),
            ("A", "Land ho!", "yell woke the crew."),
            ("The", "Oh, not again!", "thought made him laugh."),
            ("Then came the", "Help!", "cry."),
            ("She heard the", "Help!", "desperate cry from the hill."),
            ("Then the", "Help!", "cry burst from the doorway."),
            ("She heard the", "Help!", "cry pierce her ears."),
            ("She heard the", "Wait for me!", "call grow faint."),
            ("She heard the", "Help! Come quick!", "sound that came from the alley."),
            ("Nora heard the", "Help! Come quickly!", "sound which came from the hall."),
            ("Nora heard the", "Help! we are trapped!", "sound which rang in the hall."),
            ("She heard the", "Help! Come quick!", "message which burst from the hall."),
            ("Nora heard the", "Nobody move!", "shout a guard gave."),
            ("Nora heard the", "Anybody there?", "scream recorded by the nurse."),
            ("Nora heard the", "Open up!", "voice from the attic."),
            ("Nora heard the", "Danger!", "warning repeated by the guards."),
            ("Nora heard the", "Danger!", "warning cried by the guards."),
            ("Nora heard the", "Danger!", "warning from the guard by the curtain."),
            ("Nora heard the", "Help! Run!", "cry which burst from the doorway."),
            ("Nora brushed aside the", "I can still win", "thought."),
            ("Nora brushed aside the", "The door will never open", "thought."),
            ("She pushed away the", "I am fine", "thought."),
            ("She brushed aside the", "I can still win", "idea."),
            ("She pushed away the", "what if he dies", "thought."),
            ("Nora brushed aside the", "I can still win.", "thought."),
            ("Nora brushed aside the", "Run!", "thought."),
            ("Nora remembered the", "Open up!", "utterance at the door."),
            ("Nora heard the", "Run! The roof is falling!", "which came from upstairs."),
            ("Nora heard the", "Help!", "cry which came from the hall."),
            ("Nora heard the", "Help! Come quickly!", "cry which came from the hall."),
            ("She heard the", "Help!", "call again."),
            ("She heard the", "Help!", "warning on the radio."),
            ("Nora dreaded those", "Where is he?", "thoughts from the night before."),
            ("Nora hated the", "Where could I hide?", "idea that had just crossed her mind."),
            ("Nora remembered the", "Who called?", "question from the back row."),
            ("Nora heard the", "What now?", "gasp as she closed the door."),
            ("The", "Fire!", "order came too late."),
            ("The", "Fire!", "order pinned him to the spot."),
            ("She heard the", "Help!", "cry he remembered."),
            ("The", "Danger!", "warning faded away."),
            ("The", "Help!", "cry was heard by everyone."),
            ("A", "Help!", "cry rang out."),
            ("The", "Help!", "cry had been given by the boy."),
            ("They followed the", "Forward!", "shouts of the sergeants."),
            ("She heard the", "Help! Come quick!", "message which came from the hall."),
            ("She heard the", "Help! Come quick!", "voice that came from the alley."),
            ("The", "Silence!", "commands echoed."),
            ("An", "I hate you!", "whimper escaped him."),
            ("She ignored the", "Come back!", "plea he made."),
            ("He shouted the", "Stay back!", "warning at the crowd."),
            ("She whispered the", "Be quiet!", "warning to her brother."),
            ("He barked the", "Move!", "order at the recruits."),
            ("He yelled the", "Watch out!", "warning across the yard."),
            ("He muttered the", "Sorry!", "apology to his friend."),
            ("She heard the", "Halt!", "warning call from the tower."),
            ("He answered the", "Who goes there?", "challenge from the gate."),
            ("She heard the", "Wait!", "plea that she remembered."),
            ("She heard the", "Help!", "cry coming from the barn."),
            ("He gave the", "Fire!", "order."),
            ("He uttered the", "Forgive me!", "plea again."),
            ("The", "Help!", "cry die away."),
            ("The", "Help!", "cry echo down the hall."),
            ("The", "Help!", "cry hung in the air."),
            ("The", "Help!", "cry was repeated by the crowd."),
            ("She heard the", "Fire!", "order pinned him to the spot."),
            ("She ignored the", "Fire!", "order pinned him to the spot."),
            ("She heard the", "Help!", "cry die away."),
            ("She heard the", "Help!", "cry echo down the hall."),
            ("She pushed away the", "It hurts", "thought."),
            ("She pushed away the", "Nobody loves me", "thought."),
            ("She pushed away the", "I'm fine", "feeling."),
            ("She pushed away the", "I'm doomed", "fear."),
            ("She pushed away the", "He's gone", "worry."),
            ("She pushed away the", "There's no way out", "thought."),
            ("She pushed away the", "That's not fair", "thought."),
            ("But the", "Stop!", "warning rang out."),
            ("She ignored the", "Help!", "cry Tom left behind."),
        ):
            for marks in MARKS:
                with self.subTest(body=body, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, None)

    def test_labels_titles_and_plain_mentions_still_require_narration(self):
        for lead, body, tail in (
            ("Players hated the", "Hell", "mode on their first run."),
            ("She pressed the", "stop", "button twice."),
            ("She pressed the", "stop", "button that lit up."),
            ("He waited for a", "yes", "that never came."),
            ("He had heard the word", "tomorrow", "so often that it meant nothing now."),
            ("They staged the", "Oh! Calcutta!", "musical last spring."),
            ("They staged the", "Oh! Calcutta!", "musical which drew crowds."),
            ("She hummed the", "Yes! We Have No Bananas!", "which was stuck in her head."),
            ("She pressed the", "Urgent!", "lever."),
            ("They saw the", "exit", "sign."),
            ("She heard the", "Lullaby", "tune."),
            ("He printed the", "Wait! do not go!", "sign on the wall."),
            ("She recorded the", "yes", "reply."),
            ("She recorded the", "yes", "call."),
            ("She recorded the", "no comment", "reply."),
            ("Nora painted the", "Wait! do not enter", "sign which hung on the gate."),
            ("She pressed the", "Urgent!", "lever that stuck."),
            ("She pressed the", "Urgent!", "lever which gleamed."),
            ("She pressed the", "Help!", "call button."),
            ("He read the", "Danger!", "warning label."),
            ("He read the", "Danger!", "warning poster."),
            ("She bought a", "Stop!", "cry-baby doll."),
            ("Nora installed the", "Wait! do not go!", "button which lit up."),
            ("She pressed the", "Stop! do not touch!", "button that lit up."),
            ("Nora photographed the", "Stop! please wait!", "sign which sat on the desk."),
            ("Nora chose the", "Stop! don't start", "button which lit in red."),
            ("Nora pulled the", "Stop! we need help!", "lever which hung from the wall."),
            ("Nora downloaded the", "Danger!", "warning icon."),
            ("Nora saw the", "Danger!", "warning icon blinked."),
            ("Nora noticed the", "Help!", "call box was broken."),
            ("He read the", "Danger!", "warning on the door."),
            ("A", "Wet paint!", "warning hung on the bench."),
            ("He circled the", "Are you married?", "question on the form."),
            ("He ticked the", "Yes, always", "answer on the form."),
            ("He skipped the", "Who are you?", "question."),
            ("He deleted the", "First!", "comment under the video."),
            ("He typed the", "First!", "comment on the page."),
            ("She hummed the", "Help!", "chant again."),
            ("He played the", "Mamma Mia!", "call again."),
            ("He loved the", "Jeopardy!", "question about ships."),
            ("He loved the", "Jeopardy!", "answer."),
            ("He liked the", "Yahoo!", "idea."),
            ("He pulled the", "Stop!", "shout-box lever."),
            ("Nora sold the", "Help! the river is rising", "novel which lay by the door."),
            ("Nora copied the", "Why?", "question mark from the sign."),
            ("Nora clicked the", "Send!", "reply field on the screen."),
            ("Nora photographed the", "Danger!", "warning painted on the wall."),
            ("Nora photographed the", "Who goes there?", "question printed on the ticket."),
            ("Nora photographed the", "Danger!", "warning which was painted on the wall."),
            ("Nora photographed the", "Danger!", "warnings that were engraved in brass."),
            ("Nora repaired the", "Danger!", "warning LED which lit up."),
            ("Nora tapped the", "Wait! do not go!", "warning icon which lit in red."),
            ("Nora saw the", "Danger!", "warning that was clearly painted on the door."),
            ("Nora noticed the", "Danger!", "warning LED blinked."),
            ("Nora formatted the", "Come in!", "voiceover script."),
            ("Nora downloaded the", "Help! start over", "sound which played from the app."),
            ("Nora selected the", "Help! start over", "sound which came from the speaker."),
            ("Nora brushed aside the", "tomorrow", "thought."),
            ("She heard the", "Beep!", "sound from the oven."),
            ("She heard the", "Help!", "call box."),
            ("He opened the", "Any thoughts?", "comment box."),
            ("He ignored the", "Danger!", "warning signs on the fence."),
            ("He ignored the", "Danger!", "warning labels on the crate."),
            ("He heard the", "Evacuate!", "warning siren."),
            ("She tested the", "Help!", "call lever."),
            ("She tested the", "Help!", "call mode."),
            ("She described the", "Why?", "thought experiment."),
            ("She bought the", "Stop!", "cry-baby."),
            ("She heard the", "Help!", "call-out from the hall."),
            ("She heard the", "Evacuate!", "warning sound."),
            ("Nora saw the", "Danger!", "warning scrawled on the wall."),
            ("Nora saw the", "Danger!", "warning scrawled in chalk."),
            ("Nora saw the", "Beware!", "warning carved in stone."),
            ("Nora saw the", "Danger!", "warning stamped in red."),
            ("Nora saw the", "Danger!", "warning stenciled on the crate."),
            ("Nora saw the", "Danger!", "warning posted on the door."),
            ("Nora saw the", "Danger!", "warning taped to the glass."),
            ("Nora saw the", "Danger!", "warning nailed to the gate."),
            ("Nora saw the", "Danger!", "warning chalked on the board."),
            ("Nora saw the", "Danger!", "warning etched into the brass."),
            ("Nora saw the", "Danger!", "warning that has been painted on the wall."),
            ("Nora saw the", "Danger!", "warning still painted on the wall."),
            ("Nora saw the", "Danger!", "warning he painted on the wall."),
            ("Nora saw the", "Danger!", "warning he wrote on the door."),
            ("Nora saw the", "Danger!", "warning which someone painted on the wall."),
            ("Nora saw the", "Help!", "cry scrawled on the wall."),
            ("Nora saw the", "Help!", "shout painted on the wall."),
            ("Nora saw the", "Help!", "cry inscribed in stone."),
            ("Nora wrote the", "Help!", "cry."),
            ("Nora printed the", "Help!", "cry."),
            ("Nora copied the", "Help!", "cry."),
            ("The", "Are you married?", "question was typed on the form."),
            ("He saw the", "First!", "comment typed on the page."),
            ("The", "First!", "comment was typed on the page."),
            ("She reads the", "Danger!", "warning in the manual."),
            ("While reading the", "Danger!", "warning in the manual."),
            ("He read out the", "Danger!", "warning."),
            ("He wrote down the", "Danger!", "warning."),
            ("He read the", "Are you married?", "reply on the form."),
            ("He typed the", "Stop right there!", "order on the form."),
            ("He wrote the", "Stop right there!", "announcement on the form."),
            ("The", "Stop right there!", "warning was read aloud."),
            ("He read the", "Stay out!", "order on the door."),
            ("He read the", "Beware!", "announcement on the board."),
            ("He read the", "Hello!", "greeting on the card."),
            ("He read the", "Goodbye!", "farewell on the note."),
            ("He typed the", "Run!", "command on the screen."),
            ("He typed the", "Yes!", "reply on the form."),
            ("He read the", "Approved!", "response on the form."),
            ("He photographed the", "Stay out!", "order on the gate."),
            ("She saw the", "Danger!", "warning in the manual."),
            ("She saw the", "Danger!", "warning at the gate."),
            ("The", "Danger!", "warning hung from the fence."),
            ("The", "Danger!", "warning blinked on the dashboard."),
            ("The", "Danger!", "warning flashed twice."),
            ("Nora checked the", "Alert!", "warning feed."),
            ("Nora subscribed to the", "Breaking!", "announcement feed."),
            ("The", "Alert!", "warning feed stopped."),
            ("Nora edited the", "Go!", "command set."),
            ("Nora studied the", "Why?", "question set."),
            ("The", "Go!", "command set grew."),
            ("Nora checked the", "Danger!", "warning led."),
            ("Nora saw the", "Danger!", "warning red light."),
            ("Nora ignored the", "Danger!", "warning faded label."),
            ("Nora ignored the", "Danger!", "warning rusted sign."),
            ("The", "Danger!", "warning faded label peeled off."),
            ("She pressed the", "Help!", "call or reset button."),
            ("He clicked the", "Buy now!", "call to action."),
            ("Nora saw the", "Danger!", "warning cross on the door."),
            ("Nora checked the", "Danger!", "warning out-tray."),
            ("The", "Help!", "cry feed stopped."),
            ("The", "Help!", "cry box stopped."),
            ("The", "Danger!", "warning box stopped."),
            ("The", "Help!", "cry red light."),
            ("The", "Help!", "cry set."),
            ("The", "Help!", "cry led."),
            ("She pushed away the", "I Robot", "thought."),
            ("Tom shook off the", "Monday", "thought."),
            ("Tom shook off the", "Mother's Day", "idea."),
            ("Tom heard the", "Yesterday", "request on the radio."),
            ("Nora pulled the", "Stop! we need help!", "lever which lit in red."),
            ("Nora chose the", "Stop! we need help!", "mode which lit in red."),
            ("Nora saw the", "Stop! we need help!", "label which lit in red."),
            ("Nora filled the", "Stop! we need help!", "field which lit in red."),
            ("Nora ran the", "Stop! we need help!", "experiment which ended in tears."),
            ("Nora filled the", "Stop! we need help!", "field which held her name."),
            ("Nora ran the", "Stop! we need help!", "experiment which held our hope."),
            ("She heard the", "Help!", "cry-baby from the hall."),
            ("The", "Help!", "cry was inscribed on the wall."),
            ("The", "Help!", "cry was scrawled on the wall."),
            ("The", "Help!", "cry LED stayed on."),
            ("Nora noticed the", "Fire!", "order came too late."),
            ("She heard the", "Help!", "cry out-tray."),
            ("Nora opened the", "Stop! we need help!", "boxes which lit in red."),
            ("He ignored the", "Danger!", "warning which hung on the gate."),
            ("He ignored the", "Low battery!", "warning that flashed on the screen."),
            ("He ignored the", "Keep out!", "warning above the door."),
            ("He ignored the", "Keep out!", "warning that was clearly painted on the door."),
            ("Nora ignored the", "Do not feed!", "order pinned to the cage."),
            ("Nora ignored the", "Keep out!", "warning nailed to the fence."),
            ("Tom ignored the", "Wet floor!", "warning stencilled across the tiles."),
            ("Tom ignored the", "Update now!", "request displayed in the corner."),
            ("Tom wiped off the", "Wash me!", "request traced in the dust."),
            ("A", "Beware of the dog!", "warning scratched into the gate made him laugh."),
            ("He answered the", "Where were you born?", "question on the form."),
            ("The", "Danger!", "warning faded on the wall."),
            ("The", "Danger!", "warning faded in the sun."),
            ("The", "Danger!", "warning faded on the sunny side."),
            ("The", "Danger!", "warning was faded on the wall."),
            ("The", "Danger!", "warning fell off the wall."),
            ("The", "Danger!", "warning came off the door."),
            ("The", "Pay now!", "demand was sent in a letter."),
            ("The", "Danger!", "warning was sent by mail."),
            ("The", "No entry!", "order was kept in a drawer."),
            ("The", "Keep out!", "warning was repeated on every page."),
            ("The", "No entry!", "order was issued in writing."),
            ("The", "Danger!", "warning said nothing about dogs."),
            ("He ignored the", "Keep out!", "warning that said no trespassing."),
            ("He ignored the", "Keep out!", "warning from the sign."),
            ("Nora saw the", "Help!", "cry on the wall."),
            ("Nora saw the", "To arms!", "chant on the banner."),
            ("Nora saw the", "I'm fine", "thought on the page."),
            ("Nora saw the", "Help!", "cry that hung on the wall."),
            ("Nora saw the", "Help!", "cry which sat on the desk."),
            ("Nora saw the", "Help!", "cry that blinked on the screen."),
            ("Nora saw the", "Help!", "cry which flashed on the dashboard."),
            ("Nora saw the", "Help!", "cry that was framed on the wall."),
            ("Nora saw the", "Help!", "cry that was burned into the wood."),
            ("Nora saw the", "Help!", "cry that was copied into the ledger."),
            ("Nora saw the", "Help!", "cry that was underlined in red."),
            ("Nora saw the", "Help!", "cry that he read on the wall."),
            ("The", "Help!", "cry was read aloud."),
            ("The", "Help!", "cry was read on the page."),
            ("The", "Help!", "cry was framed on the wall."),
            ("The", "Help!", "cry was copied into the ledger."),
            ("The", "Help!", "cry was deleted from the log."),
            ("The", "Help!", "cry was erased from the board."),
            ("The", "Help!", "cry was underlined in red."),
            ("The", "Help!", "cry was hung on the wall."),
            ("The", "Help!", "cry hung on the wall."),
            ("The", "Help!", "cry blinked on the screen."),
            ("The", "Help!", "cry flashed on the dashboard."),
            ("The", "I'm fine", "thought was underlined in the diary."),
            ("The", "I'm fine", "thought was copied into the notebook."),
            ("The", "I'm fine", "thought was read aloud from the diary."),
            ("The", "Help!", "cry faded label peeled off."),
            ("The", "Help!", "cry rusted sign fell."),
            ("Nora saw the", "Help!", "cry rusted sign."),
            ("The", "Help!", "cry cracked plaque broke."),
            ("The", "Help!", "cry bed broke."),
            ("The", "Help!", "cry shed burned."),
            ("The", "Help!", "cry faded in the sun."),
            ("The", "Help!", "cry was faded."),
            ("The", "Help!", "cry blinked twice."),
            ("The", "Help!", "cry hung from the wall."),
            ("The", "Wet paint!", "warning fell off the truck."),
            ("The", "Help!", "cry came from the ledger."),
            ("The", "Help!", "cry came from the notebook."),
            ("The", "Help!", "cry was copied."),
            ("The", "Help!", "cry was framed."),
            ("The", "Beware!", "warning was repeated on every old torn page."),
            ("The", "Help!", "cry speed increased."),
            ("The", "Help!", "cry need for help."),
            ("The", "Help!", "cry seed in March."),
            ("The", "Help!", "cry deed at noon."),
            ("The", "No entry!", "order was kept quiet."),
            ("The", "Help!", "cry reply arrived."),
            ("She heard the", "Help!", "cry which was painted a week ago."),
            ("The", "Help!", "cry rose above the banner."),
            ("The", "Danger!", "warning was repeated in a ring binder."),
            ("Nora noticed the", "Help!", "cry die away."),
            ("Nora saw the", "Stop! we need help!", "sign which the guards had put there."),
            ("He loved the", "Mamma Mia!", "cry again."),
            ("She hummed the", "Help!", "chant from the movie."),
            ("He liked the", "Yahoo!", "thought."),
            ("She heard the", "Halt!", "warning call box."),
            ("She described the", "Halt!", "warning call."),
            ("Nora saw the", "Halt!", "warning call on the screen."),
            ("She saw the", "Beware!", "announcement."),
            ("She saw the", "First!", "comment."),
            ("She selected the", "Open up!", "voice."),
        ):
            for marks in MARKS:
                with self.subTest(body=body, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")

        for marks in MARKS:
            with self.subTest(marks=marks):
                self.assert_reading("Nora described the", "Why?", "thought experiment.", marks, "NARRATOR")

        for participle in (
            "carved chalked displayed embossed embroidered engraved etched inscribed nailed painted pasted pinned posted "
            "printed scratched scrawled scribbled sprayed stamped stenciled stencilled stitched tacked taped tattooed "
            "traced typed written").split():
            for head in ("warning", "order", "plea"):
                with self.subTest(participle=participle, head=head):
                    self.assert_reading(
                        "She ignored the", "Keep out!", f"{head} {participle} on the wall.", MARKS[0], "NARRATOR")
        for verb in (
            "read wrote typed entered posted printed copied deleted erased underlined circled ticked clicked "
            "tapped pressed skipped photographed framed saw").split() + ["crossed out", "pinned up", "tore down"]:
            for head in ("reply", "command", "warning"):
                with self.subTest(verb=verb, head=head):
                    self.assert_reading(f"He {verb} the", "Never again!", f"{head}.", MARKS[0], "NARRATOR")

    def test_the_medium_in_the_clause_separates_a_sign_from_a_voice(self):
        # "Came", "fell" and "was sent" fit both. Each pair differs only in what the clause names.
        for lead, body, written, spoken in (
            ("The", "Low battery!", "warning came up on the screen.", "warning came from the guard."),
            ("The", "Wet paint!", "warning fell off the wall.", "warning came through the wall."),
            ("The", "Stay home!", "order was sent by email.", "order was sent by the captain."),
            ("The", "Beware!", "warning was repeated on every page.", "warning was repeated on every side."),
            ("The", "Yes!", "reply came in the post.", "reply came in the dark."),
            ("The", "Help!", "cry on the poster was faded.", "cry on the stairs was faint."),
            ("The", "Help!", "cry filled the page.", "cry filled the room."),
            ("The", "Help!", "cry covered half the page.", "cry covered half the distance."),
            ("The", "Help!", "cry came from the book.", "cry came from the book shop."),
            ("The", "Help!", "cry came from the phone.", "cry came from the phone booth."),
            ("The", "Help!", "cry fell across the door.", "cry came from behind the screen."),
            ("The", "Bravo!", "cheer came off the box.", "cheer came across the box seats."),
            ("The", "Stop!", "order was given on the screen.", "order was shouted on the screen."),
            ("The", "Fire!", "order came in print.", "order came as he read the letter."),
            ("He ignored the", "Update now!", "request from his laptop.", "request from his brother."),
            ("She answered the", "Where were you born?", "question from the form.", "question from the judge."),
            ("She answered the", "Are you well?", "question that came up on the screen.", "question that came up again."),
            ("The", "Help!", "cry on the banner was red.", "cry came as she closed the book."),
            ("The", "Stay home!", "order was sent by text.", "order was sent by the guard."),
            ("The", "Stay home!", "order was sent as a text.", "order was sent by the guard."),
            ("The", "Yes!", "answer came in a text message.", "answer came in a hoarse whisper."),
            ("The", "Yes!", "reply reached her inbox at noon.", "reply reached her in the hall."),
            ("The", "No!", "reply came by return of post.", "reply came in a low voice."),
            ("The", "Never!", "reply came in his neat handwriting.", "reply came in the dark."),
            ("The", "Help!", "cry in the chat went unanswered.", "cry in the hall went unanswered."),
            ("The", "Help!", "cry on the bathroom mirror was red.", "cry on the back stairs was faint."),
            ("The", "Help!", "cry on his locker was red.", "cry on the radio was faint."),
            ("The", "Help!", "cry on the third door was red.", "cry on the third night was faint."),
            ("The", "Danger!", "warning was given in block capitals.", "warning was given in short gasps."),
            ("The", "Danger!", "warning came up on the cracked mirror.", "warning came up on the cold wind."),
            ("The", "Danger!", "warning was repeated in a footnote.", "warning was repeated in a scream."),
            ("The", "Danger!", "warning was repeated below the picture.", "warning was repeated in the yard."),
            ("The", "Danger!", "warning was made of tin.", "warning was made again."),
            ("The", "Danger!", "warning fell into the river.", "warning fell on deaf ears."),
            ("The", "Danger!", "warning came off in his hand.", "warning came off the radio."),
            ("The", "No entry!", "order was kept in a folder.", "order kept him still."),
            ("The", "Freedom!", "cry that covered the wall was red.", "cry carried over the snow."),
            ("The", "Help!", "cry came from the mail.", "cry came from the mail coach."),
            ("The", "Help!", "cry came from the card.", "cry came from the card table."),
            ("The", "Help!", "cry came from the letter.", "cry came from the letter writer."),
            ("The", "Help!", "cry came from the sign.", "cry came from the sign's owner."),
            ("The", "Help!", "cry on his white shirt was red.", "cry came from the boy in the white shirt."),
            ("The", "Help!", "cry came with the papers.", "cry came from the man with the papers."),
            ("The", "Help!", "cry on the desk was red.", "cry came across the desk."),
            ("The", "Look out!", "cry on the page made him look up.", "cry made him look up from the page."),
            ("The", "Jump!", "order fell off the wall.", "order made Tom step off the wall."),
            ("The", "Drop it!", "order was sent in a letter.", "order made the boy let go of the letter."),
            ("He ignored the", "Help!", "cry, on the wall, and walked on.", "cry, on the stairs, as he ran."),
            ("He ignored the", "Help!", "cry, in red ink, and walked on.", "cry, in a hoarse whisper, behind him."),
            ("He ignored the", "Help!", "cry, over the gate, and walked on.", "cry came over the wall."),
            ("The", "Never!", "cry on the bridge had been painted over.", "cry on the bridge rang out."),
            ("The", "Yes!", "answer over the phone was brief.", "answer came over the phone."),
            ("The", "I'm doomed", "thought on his desk was underlined.", "thought came to him over his book."),
        ):
            for marks in MARKS:
                with self.subTest(body=body, tail=written, marks=marks):
                    self.assert_reading(lead, body, written, marks, "NARRATOR")
                with self.subTest(body=body, tail=spoken, marks=marks):
                    self.assert_reading(lead, body, spoken, marks, None)
        for medium in (
            "banner book browser bubble caption chalk column comic computer crayon dashboard diary doormat email e-mail "
            "envelope form headline inbox ink label laptop letter magazine margin monitor note notice package packet page "
            "paper pencil phone placard poster print questionnaire screen sign survey telegram webpage website"
        ).split():
            with self.subTest(medium=medium):
                self.assert_reading("The", "Beware!", f"warning came in {medium}.", MARKS[0], "NARRATOR")
        for surface in "board box crate door fence gate lid shirt t-shirt wall window".split():
            for place, role in (("on", "NARRATOR"), ("onto", "NARRATOR"), ("off", "NARRATOR"), ("across", "NARRATOR"),
                                ("through", None)):
                with self.subTest(surface=surface, place=place):
                    self.assert_reading("The", "Beware!", f"warning came {place} the old {surface}.", MARKS[0], role)
        for head in ("arcade bag booth box boy cart clerk cliffs club coach counter desk door factory girl hall lab laboratory "
                     "lady library maker man mill office pit quarry reader room seller shop stall stand store table train van "
                     "woman writer").split():
            with self.subTest(head=head):
                self.assert_reading("The", "Help!", f"cry came from the paper {head}.", MARKS[0], None)
        for place in "by via from through onto of around inside across off with".split():
            with self.subTest(place=place):
                self.assert_reading("The", "Beware!", f"warning came {place} the new page.", MARKS[0], "NARRATOR")
        for verb in "bore displayed sprayed jotted signed texted tweeted emailed highlighted".split():
            with self.subTest(verb=verb):
                self.assert_reading(f"She {verb} the", "Never again!", "cry.", MARKS[0], "NARRATOR")
        self.assert_reading("She heard the", "Low battery!", "warning from his phone.", MARKS[0], None)

    def test_the_medium_before_the_quote_keeps_it_written(self):
        # A sign can "give" an order too. Each pair differs only in who or what gives it.
        for written, spoken, body, noun in (
            ("The sign gave the", "The guard gave the", "Keep out!", "warning."),
            ("The notice on the gate gave the", "The guard at the gate gave the", "Keep out!", "order."),
            ("The back of the card gave the", "The back of the crowd gave the", "Call me!", "order."),
            ("His last letter answered the", "His last guest answered the", "Where are you?", "question."),
            ("The headline screamed the", "The captain screamed the", "War!", "announcement."),
            ("The old banner carried the", "The old wind carried the", "To arms!", "cry."),
            ("The leaflet ended with the", "The parade ended with the", "To arms!", "cry."),
            ("On the banner, the", "On the bridge, the", "To arms!", "cry was faint."),
            ("Across the wall was the", "Across the valley was the", "To arms!", "cry."),
            ("Under the picture was the", "Under the bridge was the", "To arms!", "cry."),
            ("At the foot of the page was the", "At the foot of the hill was the", "Help me!", "cry."),
            ("She saw the", "She heard the", "Help!", "cry."),
            ("She pointed at the", "She laughed at the", "Boo!", "jeer."),
            ("He showed her the", "He answered with the", "Boo!", "jeer."),
            ("He tore up the", "He gave the", "Boo!", "jeer."),
            ("He read aloud the", "He cried aloud the", "Never again!", "oath."),
            ("She noted down the", "She pushed away the", "I'm a failure", "thought."),
            ("Her blog post repeated the", "Her brother repeated the", "What if we sold it?", "idea."),
        ):
            for lead, role in ((written, "NARRATOR"), (spoken, None)):
                with self.subTest(lead=lead):
                    self.assert_reading(lead, body, noun, MARKS[0], role)
        for lead, tail in (("The mail clerk gave the", "order."), ("The man with the letter gave the", "order."),
                           ("When the note fell, he gave the", "order."),
                           ("He dropped the book and shouted the", "warning."),
                           ("On the banner, the", "cry rang out.")):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Fire!", tail, MARKS[0], None)
        self.assert_reading("Whether or not the", "Help!", "cry came from the hall.", MARKS[0], None)

    @given(frame=st.sampled_from((("The {} gave the", "."), ("The old {} on the gate gave the", "."),
                                  ("On the {}, the", " was faint."), ("Under the torn {} was the", "."),
                                  ("At the gate a {} gave the", "."), ("There was a {} giving the", "."),
                                  ("The {}, old and torn, gave the", "."), ("He passed a {} with the", "."))),
           medium=st.sampled_from("banner card email form label leaflet letter note notice page poster screen sign website".split()),
           noun=st.sampled_from(("cry", "order", "warning")))
    @example(frame=("The {} gave the", "."), medium="sign", noun="warning")
    def test_no_medium_before_the_quote_frees_it(self, frame, medium, noun):
        self.assert_reading(frame[0].format(medium), "Keep out!", noun + frame[1], MARKS[0], "NARRATOR")

    @given(medium=st.sampled_from("banner book form leaflet letter note notice poster sign".split()),
           between=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ,", max_size=60),
           verb=st.sampled_from(("answered", "followed", "ignored", "obeyed", "remembered")))
    @example(medium="letter", between=", opened the second,", verb="ignored")
    @example(medium="note", between=" from Mr. Vane, had supper,", verb="obeyed")
    def test_no_words_after_a_named_text_free_the_order(self, medium, between, verb):
        self.assert_reading(f"She folded the {medium} {between} and {verb} the", "Keep out!", "order.", MARKS[0], "NARRATOR")

    def test_an_earlier_quotation_does_not_hide_the_text(self):
        for lead, body, noun, role in (
            ('The sign said "Danger" in red, but he ignored the', "Keep out!", "warning.", "NARRATOR"),
            ('She read the letter signed "Mother" and ignored the', "Come home!", "order.", "NARRATOR"),
            ('The sign said "Danger!" He ignored the', "Halt!", "order.", None),
            ('He called the book "A Sign" and ignored the', "Halt!", "order.", "NARRATOR"),
            ('He called the dog "Letter" and ignored the', "Halt!", "order.", None),
        ):
            with self.subTest(lead=lead):
                text = f'{lead} "{body}" {noun}'
                analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=self.params.auto_quote_roles))
                start = len(lead) + 1
                self.assertIn((start, start + len(body) + 1, role), analysis.get("auto_quote_spans"))

    def test_only_a_known_speaker_can_give_the_words(self):
        # A sign can stand anywhere in the sentence, so an unknown subject of "gave" keeps narration.
        for lead in ("At the gate a sign gave the", "Suddenly the screen gave the", "He knew why the notice gave the",
                     "He looked up — the sign gave the", "There was a sign giving the", "He passed a sign that gave the",
                     "The letter was short and gave the", "The sign, faded by the sun, gave the",
                     "The letter, which she had opened, gave the", "The sign he had made gave the",
                     "The letter from the bank in Leeds gave the", "The sign seemed to give the", "One of the signs gave the",
                     "The screen kept giving the", "The plinth gave the", "The card inside gave the",
                     "He came to a sign that gave the", "The captain rose. The plinth gave the",
                     "Suddenly the plinth gave the", "At the gate a sign flashed him the"):
            with self.subTest(written=lead):
                self.assert_reading(lead, "Keep out!", "order.", MARKS[0], "NARRATOR")
        for lead in ("At the gate the guard gave the", "Suddenly he gave the", "Old Tom gave the", "Mr. Vane gave the",
                     "A voice gave the", "The ferryman gave the", "One of the guards gave the", "Someone gave the",
                     "The captain read the card and gave the", "The captain, reading the card, gave the",
                     "The captain, who had the letter, gave the", "The man who read the letter gave the",
                     "The captain reading the card gave the", "The sign painter gave the", "He rose to give the",
                     "When the letter came, Tom gave the", "The day the letter came he gave the",
                     "The man with the sign gave the", "With his sign Tom gave the", "Then the officer gave the",
                     "The captain rose and slowly gave the", "On the bridge a guard gave the"):
            with self.subTest(spoken=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], None)
        for lead, body, tail, role in (
            ("At the gate a sign repeated the", "Keep out!", "cry.", "NARRATOR"),
            ("The runner dropped the letter and shouted the", "Fire!", "warning.", None),
            ("She put down the book as the", "Fire!", "cry came.", None),
            ("The ferret gave the", "Help!", "cry.", None),
            ("He said one of the signs repeated the", "Keep out!", "cry.", "NARRATOR"),
            ("The screen went dark, and hearing the", "Help!", "cry she ran.", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, body, tail, MARKS[0], role)

    def test_a_participle_beside_a_text_belongs_to_the_text(self):
        for lead in ("He stared at a sign giving the", "The guard pointed to a sign giving the",
                     "Tom stopped at a poster giving the", "Nora drove past a large poster giving the",
                     "He nearly walked into a board giving the"):
            with self.subTest(written=lead):
                self.assert_reading(lead, "Keep out!", "order.", MARKS[0], "NARRATOR")
        self.assert_reading("He walked past a poster carrying the", "To arms!", "cry.", MARKS[0], "NARRATOR")
        for lead in ("She stood by the gate giving the", "The guard at the sign gave the", "He rode past the men giving the"):
            with self.subTest(spoken=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], None)

    def test_an_object_verb_must_voice_hear_or_feel_the_words(self):
        for verb in ("penned", "reread", "misread", "proofread", "doodled", "drafted", "captioned", "graffitied", "typeset",
                     "keyed in", "washed off", "was crayoning", "hung up", "put up", "took down", "gazed down at",
                     "clicked on", "scrolled past", "pored over", "went over", "pens", "rereads"):
            with self.subTest(written=verb):
                self.assert_reading(f"She {verb} the", "Help!", "cry.", MARKS[0], "NARRATOR")
        for verb in ("penned", "reread", "captioned", "uploaded"):
            with self.subTest(thought=verb):
                self.assert_reading(f"She {verb} the", "I'm doomed", "thought.", MARKS[0], "NARRATOR")
        for verb in ("ignored", "echoed", "stifled", "took up", "led", "picked up", "laughed at", "waited for", "froze at",
                     "choked back", "was dreading"):
            with self.subTest(spoken=verb):
                self.assert_reading(f"She {verb} the", "Help!", "cry.", MARKS[0], None)
        for lead, tail in (("In his shed the", "cry came again."), ("That morning the", "cry came again."),
                           ("He slept even during the", "cries."), ("As he passed the", "cry came again."),
                           ("From one building the", "cry from the yard woke him."), ("As the light faded the", "cry came again."),
                           ("Behind the old shed the", "cry from the yard woke him."),
                           ("Every morning the", "cry from the yard woke him.")):
            with self.subTest(place=lead):
                self.assert_reading(lead, "Help!", tail, MARKS[0], None)

    def test_words_fixed_to_a_thing_or_hard_to_read_stay_written(self):
        for tail in ("was woven into the rug.", "was cast in bronze.", "was cut in the lintel.", "was stuck to the fridge.",
                     "was misread.", "was typeset.", "was illegible.", "was barely legible.", "was hard to read.",
                     "was in block capitals.", "was in Braille.", "was upside down.", "looked handwritten.", "was the headline that day.",
                     "headed the page.", "took up the whole page.", "had peeled away."):
            with self.subTest(written=tail):
                self.assert_reading("The", "Help!", f"cry {tail}", MARKS[0], "NARRATOR")
        for tail in ("was cut off.", "was cut short.", "was set aside.", "was hard to bear.", "looked real.",
                     "filled the hall.", "ended the silence.", "was the last sound he heard."):
            with self.subTest(spoken=tail):
                self.assert_reading("The", "Help!", f"cry {tail}", MARKS[0], None)
        self.assert_reading("The", "I'm doomed", "thought was stuck in her head.", MARKS[0], None)
        for lead in ("There on the page was the", "Here, on the page, was the", "On the wall, in red, was the"):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Help!", "cry.", MARKS[0], "NARRATOR")

    def test_answering_a_text_named_in_the_sentence_is_reading(self):
        for lead, body, tail, role in (
            ("He read the sign but ignored the", "Keep out!", "warning.", "NARRATOR"),
            ("The sign was old, and he ignored the", "Keep out!", "warning.", "NARRATOR"),
            ("She filled in the form and answered the", "Are you married?", "question.", "NARRATOR"),
            ("He ran through the gate and ignored the", "Halt!", "order.", None),
            ("She shut the diary and answered the", "Who is there?", "call.", "NARRATOR"),
            # The sentence goes on after "Mr.", "No. 5", three dots, or an earlier quotation.
            ("She read the letter from Mr. Vane and ignored the", "Come home!", "order.", "NARRATOR"),
            ("He studied the poster of Capt. Reed and ignored the", "Join up!", "appeal.", "NARRATOR"),
            ("He read the notice at No. 5 but ignored the", "Keep out!", "warning.", "NARRATOR"),
            ("The note from Mr. Vane gave the", "Come at once!", "order.", "NARRATOR"),
            ("The", "Come home!", "order came in Mr. Vane's letter.", "NARRATOR"),
            ("He read the sign... and ignored the", "Keep out!", "warning.", "NARRATOR"),
            ("He read the sign (it was old!) and ignored the", "Keep out!", "warning.", "NARRATOR"),
            ("Mr. Vane gave the", "Come at once!", "order.", None),
            ("The clerk of Mr. Vane gave the", "Come at once!", "order.", None),
            ("She met Mr. Vane. She ignored the", "Halt!", "order.", None),
            # The quoted words can be the subject. Then only an audible verb shows a voice.
            ("He read the sign, and the", "Keep out!", "warning made him pause.", "NARRATOR"),
            ("He read the sign, and the", "Keep out!", "warning made him pause until a guard shouted.", "NARRATOR"),
            ("The form was long, and the", "Are you married?", "question came first.", "NARRATOR"),
            ("When she opened the letter, the", "Come home!", "order startled her.", "NARRATOR"),
            ("He was reading the newspaper when the", "Halt!", "order rang out.", None),
            ("He was reading the newspaper when the", "Halt!", "order was shouted from the yard.", None),
            ("He opened the gate, and the", "Halt!", "order stopped him.", None),
            # A person reads a text, even one that no list names.
            ("He read the handbook but ignored the", "No running!", "warning.", "NARRATOR"),
            ("He spread the handbook out and ignored the", "No running!", "warning.", None),
            ("The letter came. He ignored the", "Halt!", "order.", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, body, tail, MARKS[0], role)

    def test_a_line_break_reads_like_a_space(self):
        # Plain-text books wrap their lines, so a break can fall anywhere in the sentence.
        for lead, body, tail, role in (
            ("She read the letter from Mr. Vane and ignored the", "Come home!", "order.", "NARRATOR"),
            ("When he saw the sign by the gate, the", "Keep out!", "warning made him pause.", "NARRATOR"),
            ("The sign that the guard had painted gave the", "Keep out!", "order.", "NARRATOR"),
            ("He ran through the gate and ignored the", "Halt!", "order.", None),
            ("The guard on the wall gave the", "Halt!", "order.", None),
        ):
            for at in [i for i, char in enumerate(lead) if char == " "]:
                wrapped = f"{lead[:at]}\n{lead[at + 1:]}"
                with self.subTest(wrapped=wrapped):
                    self.assert_reading(wrapped, body, tail, MARKS[0], role)
        self.assert_reading("The letter\n\nHe ignored the", "Halt!", "order.", MARKS[0], None)

    def test_a_stop_that_may_not_end_the_sentence_keeps_the_text_named(self):
        for lead in (
            "She read the letter from Rev. Vane and ignored the", "She read the letter from Messrs. Vane and ignored the",
            "She read the letter dated Jan. 5 and ignored the", "She read the letter. . . and ignored the",
            "She read the letter... Vane had signed it... and ignored the", "She read the letter - it was short! - and ignored the",
            "She read the letter (it was from Vane. He was dead.) and ignored the", "She folded the _letter_ and ignored the",
            "She read the letter [it was old. Nora hated it.] and ignored the", "She read the letter from Insp. Vane and ignored the",
            "She read the letter of Sept. Fourth and ignored the", "She read the letter from Vane Ltd. Tuesday and ignored the",
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Come home!", "order.", MARKS[0], "NARRATOR")
        for lead in ("She met Rev. Vane and ignored the", "The letter came. Rev. Vane ignored the"):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Come home!", "order.", MARKS[0], None)
        # Metamorphic check: inserting a title or month-day stop preserves written narration.
        for insert in ("from Mr. Vane ", "from Rev. Vane ", "from Messrs. Vane ", "dated Jan. 5 "):
            for template, body, tail in (
                ("She read the letter {0}and ignored the", "Come home!", "order."),
                ("The note {0}gave the", "Keep out!", "warning."),
            ):
                with self.subTest(insert=insert, template=template):
                    self.assert_reading(template.format(insert), body, tail, MARKS[0], "NARRATOR")

    def test_a_doubtful_stop_does_not_give_the_words_to_an_earlier_person(self):
        # "The rules gave the order" names no speaker. A person before three dots, or in a heading, must not supply one.
        for giver in ("The rules", "The arrow", "The brass plate", "The voice in the letter"):
            for before in (
                "", "He waited... ", "Captain Vane sat down… ", "He waited . . . ", "Captain Vane\n", "Chapter Six: The Guard\n",
                "He lived on Elm St. ", "He came at 5 p.m. ", "He waited (it was late.) ",
            ):
                with self.subTest(giver=giver, before=before):
                    self.assert_reading(f"{before}{giver} gave the", "Halt!", "order.", MARKS[0], "NARRATOR")
        for lead in (
            "He waited... The guard gave the", "The rules were old... Captain Vane gave the", "He waited... Then he gave the",
            "Captain Vane, who had\nwaited all day, gave the", "After a long wait\nCaptain Vane gave the", "Mr. J. R. Vane gave the",
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], None)
        for lead, role in (
            ("The rules (Captain Vane wrote them) gave the", "NARRATOR"),
            ("The rules (Captain Vane (and his aide) wrote them) gave the", "NARRATOR"),
            ("The last line of the book [Nora hated it.] gave the", "NARRATOR"),
            ("Nora (the rules bored her) gave the", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], role)
        # The early reading starts at "Vane". The note in the full one still decides.
        self.assert_reading("The old note on the desk from Rev. Vane gave the", "Help!", "cry.", MARKS[0], "NARRATOR")

    def test_after_a_named_text_only_a_sound_in_the_open_shows_a_voice(self):
        for lead, tail, role in (
            ("She read the letter, and the", "order rang in her ears.", "NARRATOR"),
            ("She put the letter down, but the", "order still echoed in her mind.", "NARRATOR"),
            ("She read the letter, and the", "order rang out in her head.", "NARRATOR"),
            ("She read the letter, and the", "order echoed down the years.", "NARRATOR"),
            ("He read the notice, and the", "order called to him.", "NARRATOR"),
            ("He saw the poster, and the", "order shouted at him from the page.", "NARRATOR"),
            ("He saw the poster, and the", "order was shouted from every poster.", "NARRATOR"),
            ("She read the letter, and the", "order rang out in her dreams.", "NARRATOR"),
            ("She read the letter, and the", "order echoed through the rest of her day.", "NARRATOR"),
            ("He saw the poster, and the", "order was shouted in red capitals.", "NARRATOR"),
            ("As he read the note, the", "order was shouted by the guard.", None),
            ("As he read the note, the", "order was shouted from upstairs.", None),
            ("As he read the note, the", "order rang out from the parade ground.", None),
            ("As he read the note, the", "order echoed across the yard.", None),
            ("As he read the note, the", "order rang out.", None),
            ("As he read the note, the", "order was barked behind him.", None),
            ("He read the notice, and the", "order echoed through the barn.", None),
            ("He opened the gate, and the", "order rang in his ears.", None),
            ("She read the letter, and the", "order echoed in her father's voice.", "NARRATOR"),
            ("She read the letter, and the", "order echoed in her memories of the yard.", "NARRATOR"),
            ("He saw the poster, and the", "order was shouted from every door.", "NARRATOR"),
            ("He saw the poster, and the", "order was shouted above a drawing of a tank.", "NARRATOR"),
            ("As he read the note, the", "order was shouted in a loud voice.", None),
            ("As he read the note, the", "order rang out from the engine room.", None),
            ("As he read the note, the", "order rang out from the back of the crowd.", None),
            ("As he read the note, the", "order rang out above the din.", None),
            ("As he read the note, the", "order was shouted from below.", None),
            ("As he read the note, the", "order echoed from the past.", "NARRATOR"),
            ("As he read the note, the", "order echoed from his childhood.", "NARRATOR"),
            ("As he read the note, the", "order echoed from his youth.", "NARRATOR"),
            ("As he read the note, the", "order echoed inside the warehouse.", None),
            ("As he read the note, the", "order echoed inside his head.", "NARRATOR"),
        ):
            with self.subTest(lead=lead, tail=tail):
                self.assert_reading(lead, "Come home!", tail, MARKS[0], role)

    @given(verb=st.sampled_from(("echoed", "rang", "resounded", "reverberated", "was shouted", "was screamed")),
           prep=st.sampled_from("across along around from through up".split()),
           source=st.sampled_from(("the past", "the decades", "the world", "his childhood", "another age", "the top", "the full width",
                                   "every wall", "his schooldays", "the war", "her empty life", "days gone by", "the depths of his grief")))
    @example(verb="echoed", prep="from", source="the past")
    @example(verb="was shouted", prep="across", source="the top")
    def test_a_sound_from_no_known_place_or_person_stays_written(self, verb, prep, source):
        self.assert_reading("He read the poster, and the", "Join up!", f"appeal {verb} {prep} {source}.", MARKS[0], "NARRATOR")

    def test_a_person_pictured_in_a_text_does_not_speak(self):
        for lead, role in (
            ("The man on the poster gave the", "NARRATOR"), ("Suddenly the soldier in the old photograph gave the", "NARRATOR"),
            ("The voice in the letter gave the", "NARRATOR"), ("Step 3 gave the", "NARRATOR"), ("Line 6 gave the", "NARRATOR"),
            ("The man on the poster outside gave the", "NARRATOR"), ("The boy in the painting on the page gave the", "NARRATOR"),
            ("Step Three gave the", "NARRATOR"), ("Part II gave the", "NARRATOR"), ("Step (3) gave the", "NARRATOR"),
            ("Henry IV gave the", None),
            ("The guard at the sign gave the", None), ("The guard on the wall gave the", None),
            ("The man in the comic shop gave the", None), ("Nora gave the", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Join up!", "order.", MARKS[0], role)

    def test_a_person_beside_or_behind_a_text_does_not_give_its_words(self):
        # An unlisted verb, place, or aside must not hand the words of a text to a person whom the sentence also names.
        for lead, role in (
            ("Captain Vane's last letter to his wife gave the", "NARRATOR"), ("Captain Vane's rules gave the", "NARRATOR"),
            ("The rules Captain Vane wrote gave the", "NARRATOR"), ("The rules that the captain drew up gave the", "NARRATOR"),
            ("The rules, Captain Vane wrote them, gave the", "NARRATOR"), ("The rules--Vane wrote them--gave the", "NARRATOR"),
            ("Captain Vane's sergeant gave the", None), ("The captain that Tom admired gave the", None),
            ("Captain Vane, still wet, gave the", None), ("Captain Vane -- tired now -- gave the", None),
            ("The guard waited…the rules gave the", "NARRATOR"), ("The guard waited...The rules gave the", "NARRATOR"),
            ("The guard waited--the rules gave the", "NARRATOR"), ("The guard waited…then he gave the", None),
            ("The king on the poster saluted and gave the", "NARRATOR"), ("The man on the poster, smiling, gave the", "NARRATOR"),
            ("The soldier on the poster downstairs gave the", "NARRATOR"), ("The saint in the fresco gave the", "NARRATOR"),
            ("The soldier painted on the wall gave the", "NARRATOR"), ("In the letter the captain gave the", "NARRATOR"),
            ("On the poster, Captain Vane gave the", "NARRATOR"), ("The soldier who was painted on the poster gave the", "NARRATOR"),
            ("The bell rang, the captain nodded and gave the", None),
            ("The guard in the paper hat gave the", None), ("The guard leaned on the sign by the gate and gave the", None),
            ("The guard looked up from the letter and gave the", None), ("He saw the guard on the poster and gave the", None),
            ("From the bridge the captain gave the", None),
            ("He passed a sign wedged beside the guard and giving the", "NARRATOR"),
            ("He passed a sign looming over the guard and giving the", "NARRATOR"),
            ("He passed a sign slung round the guard and giving the", "NARRATOR"),
            ("He passed a sign hanging on the wall and the guard standing and giving the", None),
            ("He paused at the corner, and he passed a sign hanging on the wall and the guard between the pillars standing and giving the", None),
            ("He walked past the sign shouting at the guard and giving the", None),
            ("Step Nineteen gave the", "NARRATOR"), ("Step #3 gave the", "NARRATOR"), ("Psalm Four gave the", "NARRATOR"),
            ("Final Step gave the", "NARRATOR"), ("In the mural gallery the guard gave the", None),
            ("The captain left, and the rules, an old poster, gave the", "NARRATOR"), ("The guard slept; the rules, a card on the door, gave the", "NARRATOR"),
            ("The soldier, shown on the poster, gave the", "NARRATOR"), ("The captain, a letter in his hand, gave the", None),
            ("The guard slept, but the rules, as always, gave the", "NARRATOR"), ("The guard slept, yet the rules, unchanged, gave the", "NARRATOR"),
            ("The guard slept, but the captain, as always, gave the", None), ("The captain waited, and a moment later, his hand raised, gave the", None),
            ("The captain rose and took his hat, still calm, gave the", None),
            ("The rules - Captain Vane wrote them - gave the", "NARRATOR"), ("The guard waited ― the rules gave the", "NARRATOR"),
            ("The guard waited.. the rules gave the", "NARRATOR"), ("Captain Jones' rules gave the", "NARRATOR"),
            ("Captain Jones gave the", None), ("Captain de Vries's rules gave the", "NARRATOR"), ("Captain de Vries gave the", None),
            ("Captain al Rashid's rules gave the", "NARRATOR"), ("Captain's daughter gave the", None),
            ("The rules his captain wrote gave the", "NARRATOR"), ("What Captain Vane wrote gave the", "NARRATOR"),
            ("On the poster above the gate a soldier gave the", "NARRATOR"), ("At the top of the poster a soldier gave the", "NARRATOR"),
            ("The soldier at the centre of the poster gave the", "NARRATOR"), ("The captain on page nine gave the", "NARRATOR"),
            ("In chapter five the captain gave the", "NARRATOR"), ("At the top of the stairs a guard gave the", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], role)
        for tail, role in (
            ("cry was too faint to read behind the ivy.", "NARRATOR"), ("cry was too faint to read from the road out there.", "NARRATOR"),
            ("cry was too far off to read.", "NARRATOR"), ("cry was too faint to hear behind the ivy.", None),
            ("cry was too faint to read for a man without his glasses.", "NARRATOR"), ("cry was too faint to read next to the guard.", "NARRATOR"),
            ("cry was too faint to read for the captain.", "NARRATOR"),
            ("cry was too faint to read on the radio dial.", "NARRATOR"), ("cry was too faint to read on the speaker's grille.", "NARRATOR"),
            ("cry was too faint to read over the speaker's grille.", "NARRATOR"),
            ("cry was too small to read on his phone.", "NARRATOR"), ("cry was too smudged to read out in the rain.", "NARRATOR"),
            ("cry was too sad to read over the radio.", None), ("cry was too sad to read over the radio at night.", None),
            ("cry was too sad to read slowly to the children.", None), ("cry was too sad to read it to her.", None),
        ):
            with self.subTest(tail=tail):
                self.assert_reading("The", "Help!", tail, MARKS[0], role)
        self.assert_reading("She ignored the", "Help!", "cry she couldn't read in the dark.", MARKS[0], "NARRATOR")
        self.assertTrue(pq._has_auto_readability_clause(" she couldn't read in the dark."))
        self.assertTrue(pq._has_auto_readability_clause(" that was too small to read on his phone."))

    def test_a_text_still_names_the_words_after_the_reader_moves_or_closes_it(self):
        # "He folded the note and obeyed the order": the order can be the one in the note.
        for lead, tail, role in (
            ("He saw the sign on the left but ignored the", "warning.", "NARRATOR"),
            ("The sign was set in the lawn, but he ignored the", "warning.", "NARRATOR"),
            ("The notice had been put up that morning, but she ignored the", "order.", "NARRATOR"),
            ("The sign on the closed door was plain, but he ignored the", "warning.", "NARRATOR"),
            ("He folded his arms, looked at the poster, and ignored the", "order.", "NARRATOR"),
            ("He dropped his bag by the sign and ignored the", "warning.", "NARRATOR"),
            ("He shut the book beside the sign and ignored the", "warning.", "NARRATOR"),
            ("She laid the form on the desk and obeyed the", "order.", "NARRATOR"),
            ("Somebody had left a notice there, but he ignored the", "warning.", "NARRATOR"),
            ("He left the sign on the gate and ignored the", "warning.", "NARRATOR"),
            ("He left the book on his desk and ignored the", "warning.", "NARRATOR"),
            ("She left the notice in place and ignored the", "order.", "NARRATOR"),
            ("He lowered the sign a few inches and ignored the", "warning.", "NARRATOR"),
            ("She put the sign back on its stand and ignored the", "warning.", "NARRATOR"),
            ("He didn't shut the book and ignored the", "warning.", "NARRATOR"),
            ("He never put the notice away and ignored the", "order.", "NARRATOR"),
            ("He could not put the poster away and ignored the", "order.", "NARRATOR"),
            ("He did not close the manual and ignored the", "warning.", "NARRATOR"),
            ("She didn't even fold the letter and ignored the", "order.", "NARRATOR"),
            ("The sign was faded, but the", "warning was ignored by everyone.", "NARRATOR"),
            ("The sign was faded, but the", "order was answered.", "NARRATOR"),
            ("He shut the ledger and ignored the", "order.", "NARRATOR"),
            ("He dropped the old newspaper and obeyed the", "order.", "NARRATOR"),
            ("She threw away the letter and ignored the", "order.", "NARRATOR"),
            ("She put the letter down and ignored the", "order.", "NARRATOR"),
            ("She set aside the book and obeyed the", "order.", "NARRATOR"),
            ("He left the book behind and obeyed the", "order.", "NARRATOR"),
            ("She lowered the placard out of sight and obeyed the", "order.", "NARRATOR"),
            ("He put the letter back and ignored the", "order.", "NARRATOR"),
            ("She put the book back on the shelf and ignored the", "order.", "NARRATOR"),
            ("The gate was open, but the", "order was ignored.", None),
            ("He read the letter as the", "order rang out.", None),
            ("He left the sign behind and ignored the", "warning.", "NARRATOR"),
            ("He dropped the old placard and ignored the", "order.", "NARRATOR"),
            ("She put the notice back on its nail and ignored the", "warning.", "NARRATOR"),
        ):
            with self.subTest(lead=lead, tail=tail):
                self.assert_reading(lead, "Keep out!", tail, MARKS[0], role)

    def test_an_order_fixed_to_a_surface_after_a_comma_stays_narrated(self):
        for tail, role in (
            ("order, which was cast in bronze.", "NARRATOR"), ("order, which was set in stone.", "NARRATOR"),
            ("order, which was woven into the mat.", "NARRATOR"), ("warning, which was illegible.", "NARRATOR"),
            ("warning, which was hard to read.", "NARRATOR"), ("warning, that is upside down.", "NARRATOR"),
            ("order, cast in iron.", "NARRATOR"), ("order, set in stone.", "NARRATOR"), ("warning, hung on the fence.", "NARRATOR"),
            ("order, graven in marble.", "NARRATOR"), ("order, cut into the stone.", "NARRATOR"),
            ("order, cut deep in the oak.", "NARRATOR"), ("order, laid out in white stones.", "NARRATOR"),
            ("order, put up by the farmer.", "NARRATOR"), ("order, which was set down in the rules.", "NARRATOR"),
            ("order, which was in red.", "NARRATOR"),
            ("warning, whose letters were cast in bronze.", "NARRATOR"),
            ("warning, whose wording was illegible.", "NARRATOR"),
            ("warning, with the words cast in bronze.", "NARRATOR"),
            ("order, cut short by the bell.", None), ("order, put to him by a stranger.", None),
            ("order, which was put down to nerves.", None),
            ("order, which was cut short.", None), ("order, which was put to him twice.", None),
            ("order, which was hard to hear.", None), ("order, set on his course.", None), ("order, given by the guard.", None),
        ):
            with self.subTest(tail=tail):
                self.assert_reading("He ignored the", "Keep out!", tail, MARKS[0], role)
        for tail in ("cry had long since been painted over.", "cry had now been painted over.", "cry was soon erased.",
                     "cry was put to the lamp post."):
            with self.subTest(tail=tail):
                self.assert_reading("The", "Help!", tail, MARKS[0], "NARRATOR")

    def test_words_between_a_sign_and_its_participle_keep_the_sign(self):
        for lead, role in (
            ("He stared at a sign warning of dogs and giving the", "NARRATOR"),
            ("He leaned over a placard showing an eye and giving the", "NARRATOR"),
            ("He stared at a sign, freshly painted, giving the", "NARRATOR"),
            ("The guard pointed at a sign he had painted giving the", "NARRATOR"),
            ("He looked up at the sign tilted at an angle and giving the", "NARRATOR"),
            ("He saw a sign tilted toward the road and giving the", "NARRATOR"),
            ("He walked by a poster stuck to the wall giving the", "NARRATOR"),
            ("He walked by a sign with a skull giving the", "NARRATOR"),
            ("She found a note left by the guard giving the", "NARRATOR"),
            ("He turned to the crowd, smiling, giving the", None),
            ("He turned to the crowd, visibly tired, giving the", None),
            ("He pointed at the sign, giving the", None),
            ("Nora stood by the sign waving and giving the", None),
            ("The guard beside the sign was leaning against the fence and giving the", None),
            ("The guard beside the sign was leaning forward giving the", None),
            ("She turned from the poster to a guard giving the", None),
            ("The man who had painted the sign was giving the", None),
            ("Nora had closed her book and was giving the", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Keep out!", "order.", MARKS[0], role)

    def test_a_relative_pronoun_points_to_the_sign_and_not_to_the_person(self):
        for lead, tail, role in (
            ("He stopped at a sign nailed to a tree that gave the", "warning.", "NARRATOR"),
            ("He stopped at a sign painted red which gave the", "warning.", "NARRATOR"),
            ("He drove past a sign with a red border that gave the", "warning.", "NARRATOR"),
            ("He stopped at a sign, painted red, which gave the", "cry.", "NARRATOR"),
            ("He stopped at a sign painted by the guard that gave the", "order.", "NARRATOR"),
            ("They marched under a banner sewn by the women that carried the", "cry.", "NARRATOR"),
            ("He put the letter down and heard a voice that gave the", "order.", None),
            ("He put the letter down and heard a voice from the well that gave the", "order.", None),
            ("He looked up at a sign tilted to one side and giving the", "order.", "NARRATOR"),
            ("He refused to put the letter down and ignored the", "warning.", "NARRATOR"),
            ("He forgot to shut the book and ignored the", "warning.", "NARRATOR"),
            ("He declined to close the book and ignored the", "warning.", "NARRATOR"),
            ("He failed to put the letter away and ignored the", "warning.", "NARRATOR"),
            ("He ignored the", "order, set down in the rules.", "NARRATOR"),
            ("He ignored the", "order, hammered into the tin.", "NARRATOR"),
            ("He ignored the", "order, picked out in white shells.", "NARRATOR"),
            ("He ignored the", "order, put there by the farmer.", "NARRATOR"),
            ("The", "cry was picked out in gold.", "NARRATOR"),
            ("He ignored the", "warning, whose letters were a foot high.", "NARRATOR"),
            ("He ignored the", "warning, whose faded paint had peeled.", "NARRATOR"),
            ("He ignored the", "warning, whose paint had faded.", "NARRATOR"),
            ("He ignored the", "warning, with the last word painted out.", "NARRATOR"),
            ("He decided not to close the book and ignored the", "warning.", "NARRATOR"),
            ("He told her to close the book and ignored the", "warning.", "NARRATOR"),
            ("He was too tired to fold the letter and ignored the", "warning.", "NARRATOR"),
            ("He told her to put the letter away and ignored the", "warning.", "NARRATOR"),
            ("He was careful not to drop the note and ignored the", "warning.", "NARRATOR"),
            ("He managed not to close the book and ignored the", "warning.", "NARRATOR"),
            ("Before he closed the book, he ignored the", "warning.", "NARRATOR"),
            ("Until Nora put the letter away, she ignored the", "warning.", "NARRATOR"),
            ("Nobody closed the book, and he ignored the", "warning.", "NARRATOR"),
            ("He should have put the letter away but ignored the", "warning.", "NARRATOR"),
            ("He half closed the book and ignored the", "warning.", "NARRATOR"),
            ("She never managed to close the book and ignored the", "warning.", "NARRATOR"),
            ("She set down the tablet on its stand and ignored the", "warning.", "NARRATOR"),
            ("She laid down the letter face up and ignored the", "warning.", "NARRATOR"),
            ("She laid the letter down carefully on the desk and ignored the", "warning.", "NARRATOR"),
            ("She put the letter down in front of him and ignored the", "warning.", "NARRATOR"),
            ("She put the card back on the mantelpiece and ignored the", "warning.", "NARRATOR"),
            ("She dropped the letter on the desk and ignored the", "warning.", "NARRATOR"),
            ("She threw the letter down on the desk and ignored the", "warning.", "NARRATOR"),
            ("He looked up at the sign swinging in the wind and giving the", "order.", "NARRATOR"),
            ("He ignored the", "order, which was in bright orange.", "NARRATOR"),
            ("He ignored the", "order, which was in pink.", "NARRATOR"),
            ("He ignored the", "order, left there by the farmer.", "NARRATOR"),
            ("He ignored the", "order, stuck there by the builders.", "NARRATOR"),
            ("Before the old man closed the book, he ignored the", "warning.", "NARRATOR"),
            ("Until his mother shut the book, he ignored the", "warning.", "NARRATOR"),
            ("Before Nora Vale closed the book, she ignored the", "warning.", "NARRATOR"),
            ("Suppose Nora closed the book, but he ignored the", "warning.", "NARRATOR"),
            ("Perhaps Nora closed the book, but he ignored the", "warning.", "NARRATOR"),
            ("Nobody ever closed the book, and he ignored the", "warning.", "NARRATOR"),
            ("Nobody got up and closed the book, and he ignored the", "warning.", "NARRATOR"),
            ("Neither boy put the letter away, and both ignored the", "warning.", "NARRATOR"),
            ("He rarely closed the book and ignored the", "warning.", "NARRATOR"),
            ("He wished he had closed the book but ignored the", "warning.", "NARRATOR"),
            ("He wanted to get up and put the letter away but ignored the", "warning.", "NARRATOR"),
            ("He closed the book halfway and ignored the", "warning.", "NARRATOR"),
            ("He folded the letter open and ignored the", "warning.", "NARRATOR"),
            ("He put the letter down in the middle of the desk and ignored the", "warning.", "NARRATOR"),
            ("She put the card back above the fire and ignored the", "warning.", "NARRATOR"),
            ("He put the letter down upon the desk and ignored the", "warning.", "NARRATOR"),
            ("He put the letter down very carefully on the desk and ignored the", "warning.", "NARRATOR"),
            ("He put the letter down, open, and ignored the", "warning.", "NARRATOR"),
            ("She laid the letter down before the king and ignored the", "warning.", "NARRATOR"),
            ("He threw the letter across the desk and ignored the", "warning.", "NARRATOR"),
            ("He left the letter behind on the desk and ignored the", "warning.", "NARRATOR"),
            ("He put the letter away, took it out again, and ignored the", "warning.", "NARRATOR"),
            ("He looked up at the sign dangling from a chain and giving the", "order.", "NARRATOR"),
            ("He passed a sign standing in the mud and giving the", "order.", "NARRATOR"),
            ("He saw a sign on the door of the shed and giving the", "order.", "NARRATOR"),
            ("He ignored the", "order, faded by the sun.", "NARRATOR"),
            ("He ignored the", "order, which was in a childish hand.", "NARRATOR"),
            ("She put the letter back in her pocket and ignored the", "warning.", "NARRATOR"),
            ("She had already closed the book and ignored the", "warning.", "NARRATOR"),
            ("He threw the letter into the fire and ignored the", "warning.", "NARRATOR"),
            ("Finally the old man closed the book and ignored the", "warning.", "NARRATOR"),
            ("He not only closed the book but ignored the", "warning.", "NARRATOR"),
            ("He put the letter down when the guard shouted and ignored the", "warning.", "NARRATOR"),
            ("He managed to quietly put the letter away and ignored the", "warning.", "NARRATOR"),
            ("He put the book back on the top shelf and ignored the", "warning.", "NARRATOR"),
            ("He put the letter down with a sigh and ignored the", "warning.", "NARRATOR"),
            ("He closed the book on the desk and ignored the", "warning.", "NARRATOR"),
            ("After he put the letter away, he ignored the", "warning.", "NARRATOR"),
            ("He ignored the", "order, with the last word drawn out.", None),
            ("He remembered to shut the book and ignored the", "warning.", "NARRATOR"),
            ("She chose to close the diary and obeyed the", "order.", "NARRATOR"),
            ("He ignored the", "order, whose echo rang out.", None),
            ("He ignored the", "order, put to him by the guard.", None),
            ("The", "cry was picked up by the crowd.", None),
            ("He turned to the guard that gave the", "order.", None),
            ("He turned from the sign to the guard that gave the", "order.", None),
            ("It was Nora that gave the", "order.", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Keep out!", tail, MARKS[0], role)

    def test_a_sentence_capital_is_no_evidence_of_a_name(self):
        for lead in ("It gave the", "It also gave the", "The sign hung on the gate. It gave the", "Both gave the",
                     "Two signs stood there. Both gave the", "Nothing gave the", "Words gave the", "Graffiti gave the",
                     "Lettering gave the", "Road markings gave the", "Old notices in red gave the", "The Tribune gave the",
                     "The Plinth gave the", "Times gave the", "Seldom gave the",
                     "He looked at the sign, which gave the", "The plinth, which gave the"):
            with self.subTest(written=lead):
                self.assert_reading(lead, "Keep out!", "order.", MARKS[0], "NARRATOR")
        for lead in ("Nora gave the", "Nora Vane gave the", "Nora herself gave the", "Emily gave the", "Then Sally gave the",
                     "Billy never gave the", "Nora read the note and gave the", "Tom put down the letter and gave the",
                     "Tom turned and gave the", "He saw that Nora gave the", "Hodge, who hated noise, gave the",
                     "After a pause, Nora still tired gave the",
                     "It was Nora who gave the", "He looked at the plinth, then at the guard, who gave the"):
            with self.subTest(spoken=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], None)
        self.assert_reading("The letter, which held the", "Help!", "cry, was torn.", MARKS[0], "NARRATOR")

    def test_an_unlisted_participle_keeps_a_cry_written(self):
        for tail in ("cry was handwritten.", "cry was hand-written.", "cry was hand-lettered.", "cry was typewritten.", "cry was rewritten.",
                     "cry had been spray-painted on the bridge.", "cry was misspelt.", "cry was misspelled.",
                     "cry was daubed in red.", "cry was chiselled into the stone.", "cry was sewn in red thread.",
                     "cry was cut into the bark.", "cry was uploaded.", "cry was italicised.", "cry wasn't capitalised.",
                     "cry which was gouged into the bark was old.", "cry that he repainted was red.", "cry that he repaints was red.", "cry that she sews was red.",
                     "cry he daubs was red.", "cry he chisels was old.",
                     "cry had been scorched into the wood.", "thought was overwritten."):
            with self.subTest(written=tail):
                self.assert_reading("The", "Help me!", tail, MARKS[0], "NARRATOR")
        for tail in ("cry was answered at once.", "cry was unanswered.", "cry was half-choked.", "cry was cut short.",
                     "cry was heard for miles.", "cry was indeed loud.", "cry was so ragged that he shivered.",
                     "cry was led by Tom.", "cry was muffled by the door.", "cry was hoarse.",
                     "thought was pushed away.", "thought was replaced by another."):
            with self.subTest(spoken=tail):
                self.assert_reading("The", "Help me!", tail, MARKS[0], None)
        for lead in ("She rewrote the", "She spray-painted the", "He misspelled the", "He chiselled the", "He daubed the",
                     "They reposted the", "She sewed the"):
            with self.subTest(written=lead):
                self.assert_reading(lead, "Help me!", "cry.", MARKS[0], "NARRATOR")
        self.assert_reading("She repressed the", "I'm fine", "thought.", MARKS[0], None)

    def test_words_called_a_text_stay_written(self):
        for lead, tail in (("He ignored the", "order, a telegram."), ("He ignored the", "order, a letter from his father."),
                           ("He ignored the", "order, which was an unsigned letter."), ("The", "cry was just graffiti."),
                           ("The", "cry is a caption."), ("The", "cry was only a tweet."),
                           ("He laughed at the", "cry in the cartoon."), ("He laughed at the", "cry in the advert."),
                           ("He ignored the", "order, texted at midnight.")):
            with self.subTest(written=(lead, tail)):
                self.assert_reading(lead, "Come home!", tail, MARKS[0], "NARRATOR")
        for lead, tail in (("He ignored the", "shout, a letter in his hand."), ("The", "shout was a false alarm."),
                           ("The", "shout was a bad sign."), ("The", "shout, an old man's, came too late.")):
            with self.subTest(spoken=(lead, tail)):
                self.assert_reading(lead, "Come home!", tail, MARKS[0], None)

    def test_a_medium_that_holds_or_carries_the_words_keeps_them_written(self):
        for written, spoken, noun in (
            ("She held up a banner with the", "She threw down the banner with the", "cry."),
            ("A leaflet with the", "A man with the", "cry fell."),
            ("The letter was full of the", "The street was full of the", "cry."),
            ("The wall was full of the", "The hall was full of the", "cry."),
            ("At the end of the letter came the", "At the end of the street came the", "cry."),
            ("On the last page came the", "On the last night came the", "cry."),
            ("In his last letter to her, the", "In his last talk with her, the", "cry came twice."),
            ("On the poster, the", "Over the phone, the", "cry was faint."),
        ):
            for lead, role in ((written, "NARRATOR"), (spoken, None)):
                with self.subTest(lead=lead):
                    self.assert_reading(lead, "Help!", noun, MARKS[0], role)
        for written, spoken in (
            ("order came as a telegram.", "order came as a surprise."),
            ("order came that night, by email.", "order came that night, by the door."),
            ("order came that night, in a telegram.", "order came that night, in a whisper."),
            ("order sent her by email shook her.", "order sent her home."),
            ("cry from the man came by letter.", "cry from the man came by night."),
            ("cry on the poster shouted at him.", "cry on the stairs shouted at him."),
            ("cry in the pamphlet rang out.", "cry in the video rang out."),
            ("cry in the subtitles was wrong.", "cry in the hall was wrong."),
            ("cry in the script was wrong.", "cry in the book shop was wrong."),
        ):
            for tail, role in ((written, "NARRATOR"), (spoken, None)):
                with self.subTest(tail=tail):
                    self.assert_reading("The", "Come home!", tail, MARKS[0], role)

    def test_a_very_long_lead_stays_cheap(self):
        for lead in ("in the letter from the bank " * 3000 + "came the ", "He " + "to not " * 3000 + "x gave the "):
            with self.subTest(lead=lead[:20]):
                start = time.perf_counter()
                pq._is_auto_utterance_noun(lead, "Help!", " cry.", article_start=len(lead) - 4)
                self.assertLess(time.perf_counter() - start, 2)

    def test_a_voice_can_be_given_or_still_be_on_its_way(self):
        for lead, body, tail in (("He gave the", "Fire!", "order."), ("He uttered the", "Forgive me!", "plea again.")):
            with self.subTest(lead=lead):
                self.assert_reading(lead, body, tail, MARKS[0], None)
        for verb in ("bellowed", "hissed", "growled", "snapped", "sobbed", "called out", "shouted out", "shouted back"):
            with self.subTest(verb=verb):
                self.assert_reading(f"He {verb} the", "Never!", "reply.", MARKS[0], None)
        for noun in ("cry", "warning"):
            for verb in "coming drifting dying echoing fading floating growing rising ringing".split():
                with self.subTest(noun=noun, verb=verb):
                    self.assert_reading("She heard the", "Look out!", f"{noun} {verb}.", MARKS[0], None)

    def test_the_words_before_the_article_decide_for_dual_use_nouns(self):
        for lead in ("She turned {} the", "{} the"):
            for word in (
                "after although and as because before but even first if just maybe next nor now once only or perhaps so soon "
                "still suddenly that then though until when where while yet").split():
                with self.subTest(lead=lead, word=word):
                    lead_text = lead.format(word if lead[0] == "S" else word.capitalize())
                    self.assert_reading(lead_text, "Fire!", "order rang out.", MARKS[0], None)
        for lead, body, tail, role in (
            ("She brushed aside the", "What if he dies?", "question.", None),
            ("She pushed away the", "Never!", "answer.", "NARRATOR"),
            ("She knew the", "Help!", "cry echoed through the hall.", None),
            ("She obeyed the", "Halt!", "order.", None),
            ("She heeded the", "Look out!", "warning.", None),
            ("He followed the", "March!", "command.", None),
            ("The", "Fire!", "shout made him turn, his eyes on the page.", None),
            ("She heard the", "Mama, Papa", "cry from the crib.", None),
            ("She heard the", "Danger!", "warning on the wall.", "NARRATOR"),
            ("The", "Help!", "cry crudely painted in red was old.", "NARRATOR"),
            ("She saw the", "Help!", "cry he wrote in red.", "NARRATOR"),
        ):
            with self.subTest(lead=lead, tail=tail):
                self.assert_reading(lead, body, tail, MARKS[0], role)

    def test_a_title_in_thought_position_requires_narration(self):
        for body, role in (("I, Robot", "NARRATOR"), ("It's a Wonderful Life", "NARRATOR"),
                           ("You Can’t Take It with You", "NARRATOR"), ("It's a wonderful life", None),
                           ("I'm Tom's father", None), ("It's Tom", None), ("I AM DOOMED", None), ("Oh No!", None),
                           ("Stop Right Now!", None), ("Never!", None), ("I'm in", None)):
            for noun in ("thought", "idea"):
                with self.subTest(body=body, noun=noun):
                    self.assert_reading("He pushed away the", body, f"{noun}.", MARKS[0], role)
        for lead, body, tail, role in (
            ("She hummed the", "Stop! In the Name of Love!", "chant from the movie.", "NARRATOR"),
            ("She hummed the", "Don't Stop Me Now!", "chant from the movie.", "NARRATOR"),
            ("He loved the", "What's Going On?", "cry again.", "NARRATOR"),
            ("He liked the", "It's a Wonderful Life!", "thought.", "NARRATOR"),
            ("She sang the", "We Are the Champions!", "chant.", "NARRATOR"),
            ("She played the", "Bridge over Troubled Water!", "chant.", "NARRATOR"),
            ("He loved the", "I can't stop laughing!", "cry.", None),
        ):
            with self.subTest(body=body, tail=tail):
                self.assert_reading(lead, body, tail, MARKS[0], role)

    def test_written_subjects_passives_and_quantified_text_actions_stay_narration(self):
        for lead, body, tail in (
            ("The screen gave the", "Low battery!", "warning."),
            ("The laptop gave the", "Update now!", "warning."),
            ("The sign gave the", "Keep out!", "warning."),
            ("The label gave the", "Danger!", "warning."),
            ("The email gave the", "Stay home!", "order."),
            ("The form gave the", "Where were you born?", "question."),
            ("The notice gave the", "No entry!", "order."),
            ("Signs gave the", "Keep out!", "warning."),
            ("The banner carried the", "Help!", "cry."),
            ("The poster had the", "Help!", "cry."),
            ("The diary held the", "I'm fine", "thought."),
            ("The notebook contained the", "I'm fine", "thought."),
            ("The screen flashed the", "Help!", "cry."),
            ("The ledger recorded the", "Help!", "cry."),
            ("The wall held the", "Help!", "cry."),
            ("The phone gave the", "Low battery!", "warning."),
            ("The", "Help!", "cry was painted a week ago."),
            ("The", "Help!", "cry was read a second time."),
            ("The", "Help!", "cry was copied a dozen times."),
            ("The", "Help!", "cry was typed an hour ago."),
            ("The", "Help!", "cry was posted the next morning."),
            ("The", "Help!", "cry was pinned a foot above the door."),
            ("Nora saw the", "Help!", "cry that was painted a week ago."),
            ("The", "I'm fine", "thought was underlined a few times."),
            ("The", "Stay home!", "order was sent to her inbox."),
            ("The", "Stay home!", "order was sent to his phone."),
            ("The", "Stay home!", "order was sent to the office printer."),
            ("The", "Help!", "cry was attached to the email."),
            ("The", "Help!", "cry stuck to the wall."),
            ("She saw the", "Help!", "cry above the door."),
            ("She saw the", "Help!", "cry over the gate."),
            ("She saw the", "Help!", "cry under the headline."),
            ("The", "Help!", "cry hung on the back of the door."),
            ("The", "Danger!", "warning was repeated on the back of every door."),
            ("She saw the", "Help!", "cry, painted in red, on the wall."),
            ("He ignored the", "Danger!", "warning, posted on the door, and walked in."),
            ("The", "Help!", "cry appeared in a book called History."),
            ("The", "Beware!", "warning came from a manual called Safety."),
            ("The", "Danger!", "warning was kept in a ring binder."),
            ("Nora saw the", "Help!", "cry that her brother painted."),
            ("Nora saw the", "Help!", "cry that she carefully painted."),
            ("Nora saw the", "Help!", "cry that he had just written."),
            ("The", "Help!", "cry that had never been painted faded."),
            ("She typed only the", "Help!", "cry."),
            ("She wrote just the", "Help!", "cry."),
            ("She deleted all the", "Help!", "cries."),
            ("She copied even the", "I'm fine", "thought."),
            ("She inscribed the", "Help!", "cry."),
            ("She engraved the", "Help!", "cry."),
            ("She drew the", "Help!", "cry."),
            ("He tapped the", "Help!", "cry."),
            ("She tapped out the", "Never again!", "curse."),
            ("He read to them the", "Never again!", "oath."),
            ("Tom peeled off the", "Help!", "cry."),
            ("She was painting the", "Help!", "cry."),
            ("The", "Help!", "cry faded wooden sign fell."),
            ("The", "Help!", "cry faded label slowly peeled off."),
            ("The", "Help!", "cry faded sign-board broke."),
            ("The", "Help!", "cry reply was typed."),
            ("The", "Danger!", "warning came up in the app."),
            ("The", "Low battery!", "warning came up on the panel."),
            ("The", "No entry!", "order was kept in a folder."),
            ("Nora saw the", "Help!", "cry in the log."),
            ("The", "Help!", "cry was in red paint."),
            ("The", "Help!", "cry was in the dust."),
        ):
            for marks in MARKS:
                with self.subTest(lead=lead, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")
        for lead, body, tail in (
            ("The guard at the gate gave the", "Halt!", "order."),
            ("The man in the red shirt gave the", "Fire!", "order."),
            ("The radio gave the", "Danger!", "warning."),
            ("The phone shouted the", "Stop!", "order."),
            ("The phone was shouting the", "Stop!", "order."),
            ("The captain gave the", "Halt!", "order at the gate."),
            ("He gave the", "Fire!", "order to the guards."),
            ("The", "Help!", "cry came over the wall."),
            ("The", "Help!", "cry drifted over the fence."),
            ("The", "Help!", "cry startled Nora when she arrived."),
            ("The", "Help!", "cry helped Nora get lost."),
            ("The", "Help!", "cry marked the start of the battle."),
            ("The", "Stop!", "order was called out on the screen."),
            ("She saw the", "Oh, not again!", "thought cross his face."),
            ("The", "Never!", "cry on the bridge was faint."),
            ("In the book shop, the", "Help!", "cry startled everyone."),
            ("In the mail room, the", "Help!", "cry made him jump."),
            ("In the phone booth, the", "Help!", "cry came out muffled."),
            ("From the window, the", "Help!", "cry startled him."),
            ("On the phone, the", "Help!", "cry sounded faint."),
            ("Over the phone, the", "Help!", "cry sounded faint."),
        ):
            with self.subTest(lead=lead, tail=tail):
                self.assert_reading(lead, body, tail, MARKS[0], None)

    def test_medium_verb_forms_fronted_clauses_text_actions_and_passives(self):
        for lead, body, tail in (
            ("The sign is giving the", "Keep out!", "warning."),
            ("The screen was giving the", "Low battery!", "warning."),
            ("Signs give the", "Keep out!", "warning."),
            ("The signs give the", "Keep out!", "warning."),
            ("The sign will give the", "Keep out!", "warning."),
            ("The screen might give the", "Low battery!", "warning."),
            ("The sign did not give the", "Keep out!", "warning."),
            ("The sign only gave the", "Keep out!", "warning."),
            ("The banners carry the", "Help!", "cry."),
            ("The banners only carry the", "Help!", "cry."),
            ("The banners carry the", "Help!", "cry that echoed in his head."),
            ("The banners on the gate carry the", "Help!", "cry that echoed in his head."),
            ("At the foot of the page, the", "Help me!", "cry was faint."),
            ("The", "Help!", "cry was whispered about on the screen."),
            ("The banners were carrying the", "Help!", "cry."),
            ("The banner might carry the", "Help!", "cry."),
            ("The banner only carried the", "Help!", "cry."),
            ("The screen will flash the", "Help!", "cry."),
            ("The screens flash the", "Help!", "cry."),
            ("The diaries hold the", "I'm fine", "thought."),
            ("The signs display the", "Help!", "cry."),
            ("The posters show the", "Help!", "cry."),
            ("The sign had given the", "Help!", "cry."),
            ("The letter brought the", "Help!", "cry."),
            ("The banner had borne the", "To arms!", "cry."),
            ("The diary had shown the", "I'm fine", "thought."),
            ("The screen didn't flash the", "Help!", "cry."),
            ("The screen flashed him the", "Help!", "cry."),
            ("The diary showed her the", "I'm fine", "thought."),
            ("The banner showed the crowd the", "To arms!", "cry."),
            ("On the back of the card, the", "Help!", "cry was red."),
            ("On the top of the page, the", "I'm fine", "thought was faint."),
            ("In the corner of the poster, the", "Help!", "cry was red."),
            ("In the margin of the ledger, the", "Stop!", "cry was faint."),
            ("On the page sat the", "I'm fine", "thought."),
            ("On the screen flashed the", "Help!", "cry."),
            ("On the wall glowed the", "Help!", "cry."),
            ("On the form, he answered the", "Where were you born?", "question."),
            ("On the sign, he ignored the", "Keep out!", "warning."),
            ("In the letter, he ignored the", "Stay home!", "order."),
            ("In the email, she obeyed the", "Stay home!", "order."),
            ("In the diary, she found the", "I'm fine", "thought."),
            ("From the screen, the", "Help!", "cry stared back."),
            ("She read him the", "Help!", "cry."),
            ("He wrote her the", "Help!", "cry."),
            ("She texted him the", "Help!", "cry."),
            ("She emailed her the", "Help!", "cry."),
            ("He read out loud the", "Never again!", "oath."),
            ("She was reading to him the", "Help!", "cry."),
            ("He read to Nora the", "Help!", "cry."),
            ("They display the", "Help!", "cry."),
            ("They show the", "Help!", "cry."),
            ("She was penciling the", "Help!", "cry."),
            ("She transcribed the", "Help!", "cry."),
            ("She published the", "Help!", "cry."),
            ("She edited the", "Help!", "cry."),
            ("She faxed the", "Help!", "cry."),
            ("She struck out the", "Help!", "cry."),
            ("The", "Help!", "cry was emailed an hour ago."),
            ("The", "Help!", "cry was texted to her."),
            ("The", "Help!", "cry was tweeted yesterday."),
            ("The", "I'm fine", "thought was jotted down."),
            ("The", "Help!", "cry was photographed."),
            ("The", "Help!", "cry was spelt in red."),
            ("The", "Help!", "cry was torn down."),
            ("The", "Help!", "cry was wiped off."),
            ("The", "Help!", "cry was transcribed."),
            ("The", "Help!", "cry was published in 1920."),
            ("The", "Help!", "cry must be printed."),
            ("The", "Help!", "cry can be deleted."),
            ("The", "Help!", "cry may be copied."),
            ("The", "Help!", "cry should have been printed."),
            ("The", "Help!", "cry got painted over."),
            ("The", "Help!", "cry stayed written."),
            ("The", "Help!", "cry that wasn't painted faded."),
            ("The", "Help!", "cry that he paints looks bold."),
            ("The", "Help!", "cry that he reads every day moved him."),
            ("The", "Help!", "cry that he was painting looked bright."),
            ("He ignored the", "Stay home!", "order, sent by email."),
            ("He ignored the", "Keep out!", "warning, from the sign."),
            ("He ignored the", "Keep out!", "warning, stuck to the door."),
            ("He ignored the", "Keep out!", "warning, faded in the sun."),
            ("The", "Help!", "cry on the wall was painted by the man who shouted."),
            ("The sign gave the", "Keep out!", "warning that echoed in his head."),
            ("The", "Help!", "cry on the screen was whispered about."),
            ("The", "Help!", "cry assembly broke."),
        ):
            for marks in MARKS:
                with self.subTest(lead=lead, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")
        self.assertIsNotNone(pq._AUTO_UTTERANCE_WRITTEN_TAIL.match(" that he didn't paint."))
        self.assertIsNotNone(pq._AUTO_UTTERANCE_WRITTEN_TAIL.match(" that she did not type."))

    def test_fail_closed_subjects_auxiliaries_carriers_and_spoken_boundaries(self):
        for lead, body, tail in (
            ("He passed a sign that had been giving the", "Keep out!", "order."),
            ("He passed a sign that had been carrying the", "Help!", "cry."),
            ("He passed a sign that will be giving the", "Keep out!", "order."),
            ("He passed a sign that can give the", "Keep out!", "order."),
            ("He passed a sign that won't give the", "Keep out!", "order."),
            ("He passed a sign that can't give the", "Keep out!", "order."),
            ("He passed a sign that wasn't giving the", "Keep out!", "order."),
            ("He passed a sign that isn't giving the", "Keep out!", "order."),
            ("He passed a sign that wouldn't give the", "Keep out!", "order."),
            ("He passed a sign that couldn't give the", "Keep out!", "order."),
            ("He passed a sign that shouldn't give the", "Keep out!", "order."),
            ("He passed signs that don't give the", "Keep out!", "order."),
            ("He passed signs that weren't giving the", "Keep out!", "order."),
            ("He passed a sign that doesn't carry the", "Help!", "cry."),
            ("He passed a sign that will carry the", "Help!", "cry."),
            ("He passed signs that carry the", "Help!", "cry."),
            ("The man who passed a sign that gave the", "Keep out!", "order."),
            ("The guard who saw the sign that gave the", "Keep out!", "warning."),
            ("The captain who read the sign that carried the", "Help!", "cry."),
            ("He passed a sign that flashed Nora the", "Help!", "cry."),
            ("At the gate the signs carry the", "Help!", "cry."),
            ("At the gate a sign will carry the", "Help!", "cry."),
            ("At the gate a banner might carry the", "Help!", "cry."),
            ("At the gate the screens flash the", "Help!", "cry."),
            ("At the gate a screen will flash the", "Help!", "cry."),
            ("At the gate the diaries hold the", "I'm fine", "thought."),
            ("At the gate a sign flashed the crowd the", "Help!", "cry."),
            ("At the gate a screen flashed Nora the", "Help!", "cry."),
            ("At the gate a sign gave Nora the", "Help!", "cry."),
            ("The letter was short and will carry the", "Help!", "cry."),
            ("The sign, faded by the sun, will carry the", "Help!", "cry."),
            ("The signs, faded by the sun, carry the", "Help!", "cry."),
            ("The signs, faded by the sun, flash the", "Help!", "cry."),
            ("The sign has been giving the", "Keep out!", "warning that echoed in his head."),
            ("The sign had not been carrying the", "Help!", "cry that echoed in his head."),
            ("The sign would never have given the", "Keep out!", "warning that echoed in his head."),
            ("The phone flashed Nora the", "Help!", "cry."),
            ("The margin of the board held the", "Help!", "cry."),
            ("The", "Help!", "cry hung at the margin of the desk."),
            ("The sign glowed. It gave the", "Keep out!", "warning."),
            ("It gave the", "Keep out!", "order."),
            ("Something gave the", "Keep out!", "warning."),
            ("Nothing gave the", "Keep out!", "warning."),
            ("Everything gave the", "Keep out!", "warning."),
            ("There was a plinth giving the", "Keep out!", "order."),
            ("There stood a sign painted red giving the", "Keep out!", "order."),
            ("Here stood a sign painted red giving the", "Keep out!", "order."),
            ("All day a plinth gave the", "Keep out!", "order."),
            ("Two plinths gave the", "Keep out!", "order."),
            ("Three red plinths gave the", "Keep out!", "order."),
            ("One plinth gave the", "Keep out!", "order."),
            ("Both plinths gave the", "Keep out!", "order."),
            ("Both gave the", "Keep out!", "order."),
            ("Nearby stood a plinth giving the", "Keep out!", "order."),
            ("Red plinths gave the", "Keep out!", "order."),
            ("Big plinths gave the", "Keep out!", "order."),
            ("Today signs painted red gave the", "Help!", "cry."),
            ("In New York a sign painted red gave the", "Keep out!", "order."),
            ("On Elm Street a sign painted red gave the", "Keep out!", "order."),
            ("At the corner signs he made gave the", "Help!", "cry."),
            ("At the gate Tom's sign gave the", "Keep out!", "order."),
            ("At the gate Tom's sign, old and torn, gave the", "Keep out!", "order."),
            ("The plinth gave out the", "Keep out!", "order."),
            ("The", "Come home!", "order came that night, in a telegram from Leeds."),
            ("The", "Come home!", "order came that night, in an email from the boss."),
            ("The", "Come home!", "order came that night, in a letter from London."),
            ("The", "Come home!", "order came that night, on a postcard from Paris."),
            ("The", "Come home!", "order came that night, as a telegram."),
            ("The", "Come home!", "order came as a cable."),
            ("The", "Come home!", "order came in a cable."),
            ("In the letter, he could not ignore the", "Stay home!", "order."),
            ("On the form, he wouldn't answer the", "Where were you born?", "question."),
            ("On the sign, he simply ignored the", "Keep out!", "warning."),
            ("In the email, she quickly obeyed the", "Stay home!", "order."),
            ("He ignored the", "Keep out!", "warning, old and faded, on the door."),
            ("He ignored the", "Keep out!", "warning, red and peeling, on the door."),
            ("He ignored the", "Keep out!", "warning, torn and dirty, from the sign."),
            ("She heard the", "Help!", "cry which must have been carved in stone."),
            ("She heard the", "Help!", "cry which could have been painted on the wall."),
            ("She heard the", "Help!", "cry which had not yet been painted."),
            ("She heard the", "Help!", "cry which was already carefully painted."),
            ("The", "Help!", "cry used to be painted a week ago."),
            ("The", "Help!", "cry had to be printed."),
            ("The", "Help!", "cry wasn't even painted."),
            ("The", "Help!", "cry remained painted."),
            ("The", "Help!", "cry must not be printed."),
            ("The", "Help!", "cry on the screen was spoken of for days."),
            ("The", "Help!", "cry on the wall was spoken of for days."),
            ("The", "Help!", "cry that he tapes every day moved him."),
            ("The", "Help!", "cry that he was taping looked bold."),
            ("The", "Help!", "cry that he glues every day moved him."),
            ("The", "Help!", "cry that she redacts every day moved him."),
        ):
            for marks in MARKS:
                with self.subTest(written=lead, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")
        for lead, body, tail in (
            ("She could not bear the", "I'm doomed", "thought."),
            ("He couldn't bear the", "He's gone", "thought."),
            ("She couldn't bear the", "Help!", "cry."),
            ("During the show the", "Help!", "cry echoed through the hall."),
            ("After the show the", "Help!", "cry startled everyone."),
            ("The", "Help!", "cry startled him, so he sent word by email."),
            ("The", "Help!", "cry rang out across the yard, and he told her by email."),
            ("He shouted the", "Fire!", "order, and sent word by telegram."),
            ("Nobody gave the", "Halt!", "order."),
            ("At the gate nobody gave the", "Halt!", "order."),
            ("At the gate guards gave the", "Halt!", "order."),
            ("At the gate guards read the card and gave the", "Halt!", "order."),
            ("At the corner guards read the card and gave the", "Halt!", "order."),
            ("At the gate men gave the", "Halt!", "order."),
            ("At the corner guards gave the", "Halt!", "order."),
            ("In the yard soldiers gave the", "Charge!", "order."),
            ("On the ridge sentries gave the", "Halt!", "warning."),
            ("In the yard Tom gave the", "Halt!", "order."),
            ("In the yard Tom's guard gave the", "Halt!", "order."),
            ("In the yard Tom read the card and gave the", "Halt!", "order."),
            ("In the book shop Nora gave the", "Halt!", "order."),
            ("In New York Tom gave the", "Halt!", "order."),
            ("With the red sign Tom gave the", "Halt!", "order."),
            ("With the red sign he stood up and gave the", "Halt!", "order."),
            ("Nora read the card and gave the", "Halt!", "order."),
            ("Nora, reading the card, gave the", "Halt!", "order."),
        ):
            for marks in MARKS:
                with self.subTest(spoken=lead, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, None)

    def test_pp_medium_relatives_possessives_determined_caps_and_clause_passives(self):
        for lead, body, tail in (
            ("At the corner signs he had made gave the", "Help!", "cry."),
            ("At the corner signs she had painted gave the", "Help!", "cry."),
            ("At the corner signs they put up gave the", "Help!", "cry."),
            ("At the corner signs Tom put up gave the", "Help!", "cry."),
            ("At the corner signs Tom made gave the", "Help!", "cry."),
            ("At the corner signs that he made gave the", "Keep out!", "order."),
            ("At the corner signs that he painted blue gave the", "Help!", "cry."),
            ("At the corner signs that he made gave the", "Help!", "cry."),
            ("In the hall notices that he wrote gave the", "Keep out!", "order."),
            ("In the hall signs the guard painted gave the", "Keep out!", "order."),
            ("At the corner signs painted red gave the", "Help!", "cry."),
            ("At the corner signs painted blue gave the", "Help!", "cry."),
            ("In the yard signs painted red gave the", "Help!", "cry."),
            ("By the road posters painted red carried the", "Help!", "cry."),
            ("At the gate a guard's sign painted red gave the", "Help!", "cry."),
            ("The boy's sign painted red gave the", "Help!", "cry."),
            ("The captain's banner painted red carried the", "Help!", "cry."),
            ("The girl's diary kept hidden held the", "I'm fine", "thought."),
            ("The old man's sign painted red gave the", "Help!", "cry."),
            ("The guard's plinth gave the", "Keep out!", "order."),
            ("The New York Times gave the", "War!", "announcement."),
            ("The Evening Standard gave the", "War!", "announcement."),
            ("The Red Plinth gave the", "Keep out!", "warning."),
            ("The Fire Alarm gave the", "Evacuate!", "warning."),
            ("That Plinth gave the", "Keep out!", "warning."),
            ("Times Square gave the", "Keep out!", "warning."),
            ("Plinths that stood there gave the", "Keep out!", "order."),
            ("In old London a sign painted red gave the", "Keep out!", "order."),
            ("In the Red Plinth a sign painted red gave the", "Keep out!", "order."),
            ("In that Red Plinth a sign painted red gave the", "Keep out!", "order."),
            ("He ignored the", "Keep out!", "order, which was daubed in red."),
            ("He ignored the", "Keep out!", "order, which was uploaded yesterday."),
            ("He ignored the", "Keep out!", "order, which was chiselled in stone."),
            ("He ignored the", "Keep out!", "warning, which had been italicised."),
            ("He ignored the", "Keep out!", "order, which was capitalised."),
            ("He answered the", "Who?", "question, which was uploaded yesterday."),
            ("She obeyed the", "Stay back!", "order, which was daubed in red."),
            ("He ignored the", "Keep out!", "order, daubed in red."),
            ("He ignored the", "Keep out!", "order, chiselled in stone."),
            ("He ignored the", "Keep out!", "order, cut in stone."),
            ("The", "Help!", "cry at the entrance was chiselled in stone."),
            ("The", "Help!", "cry at the entrance was laminated."),
            ("The", "Help!", "cry by the entrance was daubed in red."),
            ("The", "Help!", "cry at the gate was uploaded yesterday."),
            ("The", "Help!", "cry that he daubed was red."),
            ("The", "Help!", "cry that he chiselled was old."),
            ("The", "Help!", "cry that he chiseled was old."),
            ("The", "Help!", "cry that she sewed was red."),
            ("The", "Help!", "cry daubed in red faded."),
            ("The", "Help!", "cry chiselled in red faded."),
            ("She reread the", "Help!", "cry."),
            ("He misread the", "Help!", "cry."),
            ("The", "Help!", "cry was reread."),
            ("The", "Help!", "cry was misread."),
            ("She typeset the", "Help!", "cry."),
            ("The", "Help!", "cry was typeset."),
            ("The", "Help!", "cry was cut in stone."),
            ("She recopied the", "Help!", "cry."),
            ("She uploaded the", "Help!", "cry."),
            ("She uploads the", "Help!", "cry."),
            ("She italicised the", "Help!", "cry."),
            ("She bolded the", "Help!", "cry."),
            ("She watermarked the", "Help!", "cry."),
            ("The", "Help!", "cry was UPLOADED."),
            ("The", "Help!", "cry was LAMINATED."),
            ("The", "Help!", "cries were just graffiti."),
            ("The", "Help!", "cries were only tweets."),
            ("The", "Keep out!", "orders were letters."),
            ("The", "Help!", "cry was merely lettering."),
            ("He ignored the", "Come home!", "order, a cable from Leeds."),
            ("He ignored the", "Come home!", "order, a cable."),
            ("The sign told his friend the", "Help!", "cry."),
            ("He passed a sign that flashed his friend the", "Help!", "cry."),
            ("He passed a sign that gave the old man the", "Help!", "cry."),
            ("He passed a sign that flashed the old man the", "Help!", "cry."),
            ("The runner dropped Tom's letter and gave the", "Keep out!", "order."),
        ):
            for marks in MARKS:
                with self.subTest(written=lead, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, "NARRATOR")
        for lead, body, tail in (
            ("The Old Man gave the", "Halt!", "order."),
            ("The Young Guard gave the", "Halt!", "order."),
            ("Old Tom gave the", "Halt!", "order."),
            ("Nora Brooks gave the", "Halt!", "order."),
            ("The boy's father gave the", "Halt!", "order."),
            ("The sign's guard gave the", "Halt!", "order."),
            ("At the wooden signs guards gave the", "Halt!", "order."),
            ("At the wooden signs Tom gave the", "Halt!", "order."),
            ("At the wooden signs he gave the", "Halt!", "order."),
            ("At the wooden signs the guard gave the", "Halt!", "order."),
            ("At the wooden signs Nora Vane gave the", "Halt!", "order."),
            ("At the wooden signs guards read the card and gave the", "Halt!", "order."),
            ("The", "Help!", "cry came from the soldier who was wounded."),
            ("The", "Help!", "cry meant the bridge was closed."),
            ("The", "Help!", "cry was Ted's."),
            ("The", "Help!", "cry was MUFFLED."),
            ("The", "Help!", "cry was cut short."),
            ("Bold and fierce, the", "Help!", "cry rang out."),
            ("The runner dropped Tom's letter and shouted the", "Fire!", "warning."),
        ):
            for marks in MARKS:
                with self.subTest(spoken=lead, tail=tail, marks=marks):
                    self.assert_reading(lead, body, tail, marks, None)

    def test_a_second_noun_heads_the_compound_even_when_plural(self):
        compounds = (
            ("call", "button box bell switch lever mode bells"),
            ("warning", "label light lights tape message signs posters labels siren cones lamp icon"),
            ("comment", "box card cards form"),
            ("question", "sheet mark field"),
            ("greeting", "card cards letters"),
            ("farewell", "party dinner"),
            ("reply", "badge slip envelope email field"),
            ("command", "key"),
            ("answer", "sheets"),
            ("order", "line"),
            ("thought", "experiment"),
        )
        for first, seconds in compounds:
            for second in seconds.split():
                with self.subTest(first=first, second=second):
                    self.assert_reading("She noticed the", "Stop!", f"{first} {second}.", MARKS[0], "NARRATOR")

    def test_utterance_heads_in_both_numbers(self):
        # Independent of the production set so removing a noun fails this test.
        nouns = (
            "accusation announcement answer apology appeal bark bawl bellow boast call challenge chant cheer command "
            "comment complaint confession croak cry curse demand denial exclamation farewell fear feeling gasp greeting "
            "groan growl grumble grunt hiss holler howl idea insult interjection jeer laugh moan murmur mutter oath "
            "objection order outburst plea prayer promise protest query question remark reply request response retort roar "
            "scream screech shout shriek sigh snarl sob squeak squeal suggestion taunt thought threat utterance voice "
            "wail warning whimper whisper whoop worry yell yelp"
        )
        irregular = {"apology": "apologies", "cry": "cries", "query": "queries", "reply": "replies", "worry": "worries",
                     "hiss": "hisses", "screech": "screeches"}
        for noun in nouns.split():
            for head in (noun, irregular.get(noun, noun + "s")):
                with self.subTest(head=head):
                    self.assert_reading("She heard the", "Stop right there!", head + " from the hall.", MARKS[0], None)

    def test_strong_thought_cues_and_line_breaks_keep_their_readings(self):
        for left, right in MARKS:
            for prefix, body, suffix, required in (
                ("", "The door will never open", " Nora thought.", True),
                ("Nora dismissed the intrusive ", "Run!", " thought.", True),
                ("Nora heard the ", "Run!", "\ncry from outside.", False),
            ):
                text = f"{prefix}{left}{body}{right}{suffix}"
                rows = [{"type": "SPOKEN", "text": body}, {"type": "NARRATOR", "text": suffix.strip()}]
                if prefix:
                    rows.insert(0, {"type": "NARRATOR", "text": prefix.strip()})
                with self.subTest(text=text):
                    analysis = tp.get_segment_analysis(text, self.params)
                    self.assertTrue(tp.validate_segment_for_params(text, rows, self.params, analysis)["passed"])
                    narration = [{"type": "NARRATOR", "text": text}]
                    self.assertEqual(not required, tp.validate_segment_for_params(
                        text, narration, self.params, analysis)["passed"])

    def test_older_auto_policies_keep_their_reading(self):
        # The legacy default predates the article rule. All the named grounded policies bind it.
        policies = {value for name, value in vars(pq).items()
                    if name.endswith("_AUTO_QUOTE_ROLES") and isinstance(value, str)}
        self.assertIn(pq.LEGACY_AUTO_QUOTE_ROLES, policies)
        for policy in policies - {pq.LEGACY_AUTO_QUOTE_ROLES}:
            for tail in ("cry which burst from the doorway.", "sound that came from the alley."):
                with self.subTest(policy=policy, tail=tail):
                    text = f'She heard the "Help! Come quick!" {tail}'
                    analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=policy))
                    self.assertEqual([(14, 32, "NARRATOR")], analysis["auto_quote_spans"])
        self.assertEqual("NARRATOR", pq._get_grounded_auto_quote_role(
            "She heard the ", "Help! Come quick!", " cry which burst from the doorway.", False,
            pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, earlier_reading=False))

    def test_step1_keeps_the_cry_but_retries_a_voiced_label(self):
        for lead, body, tail, is_speech in (
            ("Nora heard the", "Help!", "cries from the alley.", True),
            ("Nora heard the", "Help! Come quickly!", "sound which came from the hall.", True),
            ("Nora brushed aside the", "I can still win", "thought.", True),
            ("She pushed away the", "I'm fine", "thought.", True),
            ("Emily gave the", "Run!", "order.", True),
            ("The sign hung on the gate. It gave the", "Keep out!", "warning.", False),
            ("The", "Free Tom!", "cry was spray-painted on the bridge.", False),
            ("He ignored the", "Come home!", "order, a telegram.", False),
            ("Nora downloaded the", "Danger!", "warning icon.", False),
            ("Nora saw the", "Danger!", "warning scrawled on the wall.", False),
            ("Nora checked the", "Alert!", "warning feed.", False),
            ("He read the", "Are you married?", "reply on the form.", False),
            ("He typed the", "Stop right there!", "order on the form.", False),
            ("He wrote the", "Stop right there!", "announcement on the form.", False),
            ("The", "Stop right there!", "warning was read aloud.", False),
            ("Nora saw the", "Danger!", "warning which someone painted on the wall.", False),
            ("Nora installed the", "Wait! do not go!", "button which lit up.", False),
            ("The", "Low battery!", "warning came up on the screen.", False),
            ("She saw the", "Help!", "cry on the banner.", False),
            ("The", "Danger!", "warning faded on the wall.", False),
            ("The", "Help!", "cry faded label peeled off.", False),
            ("The", "Help!", "cry was read aloud.", False),
            ("Nora saw the", "To arms!", "chant on the banner.", False),
            ("The screen gave the", "Low battery!", "warning.", False),
            ("The sign gave the", "Keep out!", "warning.", False),
            ("The banner carried the", "Help!", "cry.", False),
            ("The", "Help!", "cry was painted a week ago.", False),
            ("The", "Help!", "cry was read a second time.", False),
            ("The", "Stay home!", "order was sent to her inbox.", False),
            ("She saw the", "Help!", "cry, painted in red, on the wall.", False),
            ("She typed only the", "Help!", "cry.", False),
            ("She hummed the", "Stop! In the Name of Love!", "chant from the movie.", False),
            ("The sign is giving the", "Keep out!", "warning.", False),
            ("Signs give the", "Keep out!", "warning.", False),
            ("The screen flashed him the", "Help!", "cry.", False),
            ("On the form, he answered the", "Where were you born?", "question.", False),
            ("She read him the", "Help!", "cry.", False),
            ("The", "Help!", "cry was emailed an hour ago.", False),
            ("The", "Help!", "cry must be printed.", False),
            ("He ignored the", "Stay home!", "order, sent by email.", False),
            ("The", "Help!", "cry on the wall was painted by the man who shouted.", False),
            ("The sign gave the", "Keep out!", "warning that echoed in his head.", False),
            ("At the gate a sign gave the", "Keep out!", "order.", False),
            ("The letter was short and gave the", "Pay now!", "order.", False),
            ("He shouted the", "Stay back!", "warning at the crowd.", True),
            ("The captain gave the", "Halt!", "order at the gate.", True),
            ("He passed a sign that had been giving the", "Keep out!", "order.", False),
            ("The man who passed a sign that gave the", "Keep out!", "order.", False),
            ("At the gate the signs carry the", "Help!", "cry.", False),
            ("The sign glowed. It gave the", "Keep out!", "warning.", False),
            ("In New York a sign painted red gave the", "Keep out!", "order.", False),
            ("The", "Come home!", "order came that night, in a telegram from Leeds.", False),
            ("In the letter, he could not ignore the", "Stay home!", "order.", False),
            ("He ignored the", "Keep out!", "warning, old and faded, on the door.", False),
            ("She heard the", "Help!", "cry which must have been carved in stone.", False),
            ("She could not bear the", "I'm doomed", "thought.", True),
            ("During the show the", "Help!", "cry echoed through the hall.", True),
            ("The", "Help!", "cry startled him, so he sent word by email.", True),
            ("At the gate guards gave the", "Halt!", "order.", True),
            ("He stared at a sign giving the", "Keep out!", "order.", False),
            ("She penned the", "Help!", "cry.", False),
            ("The", "Help!", "cry was cast in bronze.", False),
            ("The", "Help!", "cry was illegible.", False),
            ("He read the sign but ignored the", "Keep out!", "warning.", False),
            ("At the corner signs he had made gave the", "Help!", "cry.", False),
            ("At the corner signs that he made gave the", "Keep out!", "order.", False),
            ("The boy's sign painted red gave the", "Help!", "cry.", False),
            ("The New York Times gave the", "War!", "announcement.", False),
            ("That Plinth gave the", "Keep out!", "warning.", False),
            ("He ignored the", "Keep out!", "order, which was uploaded yesterday.", False),
            ("The", "Help!", "cry at the entrance was chiselled in stone.", False),
            ("The", "Help!", "cry that he daubed was red.", False),
            ("She reread the", "Help!", "cry.", False),
            ("The", "Help!", "cry was typeset.", False),
            ("The", "Help!", "cries were just graffiti.", False),
            ("He passed a sign that flashed his friend the", "Help!", "cry.", False),
            ("He passed a sign that gave the old man the", "Help!", "cry.", False),
            ("At the wooden signs guards gave the", "Halt!", "order.", True),
            ("The", "Help!", "cry came from the soldier who was wounded.", True),
            ("He ignored the", "Keep out!", "warning, which was cast in bronze.", False),
            ("He ignored the", "Keep out!", "order, which was woven into the rug.", False),
            ("He ignored the", "Keep out!", "order, which was illegible.", False),
            ("She answered the", "Who are you?", "question, which was in Braille.", False),
            ("He ignored the", "Keep out!", "warning, which was the headline.", False),
            ("He ignored the", "Keep out!", "order, which peeled away.", False),
            ("He ignored the", "Keep out!", "warning, cast in bronze.", False),
            ("The", "Help!", "cry at the entrance was cast in bronze.", False),
            ("The", "Help!", "cry at the entrance was illegible.", False),
            ("The", "Help!", "cry was CAST in bronze.", False),
            ("He pointed at a sign painted red giving the", "Keep out!", "order.", False),
            ("He pointed at a sign fixed to the gate giving the", "Keep out!", "order.", False),
            ("He pointed at a sign that he had painted giving the", "Keep out!", "order.", False),
            ("He pointed at a sign painted red and giving the", "Keep out!", "order.", False),
            ("He pointed at a sign, which was freshly painted and giving the", "Keep out!", "order.", False),
            ("He closed the book, checked the notice, and ignored the", "Keep out!", "warning.", False),
            ("He saw the sign on the left but ignored the", "Keep out!", "warning.", False),
            ("The sign was faded, but the", "Keep out!", "warning was ignored by everyone.", False),
            ("He stared at a sign warning of dogs and giving the", "Keep out!", "order.", False),
            ("He stared at a sign, freshly painted, giving the", "Keep out!", "order.", False),
            ("The", "Help!", "cry had long since been painted over.", False),
            ("He ignored the", "Keep out!", "warning, which was shouted from upstairs.", True),
            ("The", "Help!", "cry at the entrance was drowned by traffic.", True),
            ("The", "Help!", "cry was cut off when the door closed.", True),
            ("The", "Run!", "thought was stuck in her head.", True),
            ("He pointed at a gate painted red giving the", "Keep out!", "order.", True),
            ("He pointed at a sign, and she was giving the", "Keep out!", "order.", True),
            ("He pointed at a poster that he had painted while giving the", "Keep out!", "order.", True),
            ("He closed the book and obeyed the", "Keep out!", "warning from the guard.", False),
            ("He left the sign on the gate and ignored the", "Keep out!", "warning.", False),
            ("He didn't shut the book and ignored the", "Turn back!", "warning.", False),
            ("He ignored the", "Keep back!", "warning, whose letters were cast in bronze.", False),
            ("He looked up at the sign tilted at an angle and giving the", "Keep out!", "order.", False),
            ("He stopped at a sign nailed to a tree that gave the", "Keep out!", "warning.", False),
            ("They marched under a banner painted red that carried the", "Bread!", "cry.", False),
            ("He walked by a poster stuck to the wall giving the", "Join up!", "order.", False),
            ("He ignored the", "Keep out!", "order, cut into the stone.", False),
            ("He heard a voice that gave the", "Halt!", "order.", True),
            ("She was unable to shut the booklet and ignored the", "Turn back!", "warning.", False),
            ("He had not quite put the letter away and ignored the", "Turn back!", "warning.", False),
            ("He didn't quite manage to close the book and ignored the", "Turn back!", "warning.", False),
            ("He almost closed the book and ignored the", "Turn back!", "warning.", False),
            ("He barely shut the manual and ignored the", "Turn back!", "warning.", False),
            ("He tried to put the note away and ignored the", "No entry!", "warning.", False),
            ("She started to put the letter away and ignored the", "Go away!", "warning.", False),
            ("She had to put the letter away but ignored the", "Pay now!", "warning.", False),
            ("She put the letter back on the desk face up and ignored the", "Turn back!", "warning.", False),
            ("He set the tablet down on its stand and ignored the", "Keep away!", "warning.", False),
            ("He laid the letter down flat and ignored the", "Keep away!", "warning.", False),
            ("She put the book down on the counter and ignored the", "Keep away!", "warning.", False),
            ("She looked up at a sign leaning against the wall and giving the", "No entry!", "order.", False),
            ("She looked up at a sign leaning beside the new guard and giving the", "No entry!", "order.", False),
            ("She looked up at a sign propped behind the porter and giving the", "No entry!", "order.", False),
            ("She ignored the", "No entry!", "order, almost too faded to read.", False),
            ("She looked up at a sign propped up against the wall and giving the", "No entry!", "order.", False),
            ("He spotted a warning sign on the gate and giving the", "Keep out!", "order.", False),
            ("He looked up at the placard pointed toward the entrance and giving the", "Keep out!", "order.", False),
            ("She ignored the", "Stay back!", "warning, whose bold letters were cast in bronze.", False),
            ("She ignored the", "Stay back!", "warning, whose bold words were cast in bronze.", False),
            ("She ignored the", "Stay back!", "warning, with the large words cut into stone.", False),
            ("She ignored the", "Keep away!", "warning, the words set down in the rules.", False),
            ("He ignored the", "Keep out!", "order, which was in orange.", False),
            ("He ignored the", "Keep out!", "order, which was in purple.", False),
            ("He was going to shut the book but ignored the", "Turn back!", "warning.", False),
            ("He tried in vain to close the book and ignored the", "Turn back!", "warning.", False),
            ("She was expected to close the manual but ignored the", "Read first!", "warning.", False),
            ("He should have put the letter away and ignored the", "Turn back!", "warning.", False),
            ("He was supposed to have shut the book and ignored the", "Keep away!", "warning.", False),
            ("She did not manage to remember to shut the book and ignored the", "Look out!", "warning.", False),
            ("She laid the letter back on her lap and ignored the", "Pay now!", "order.", False),
            ("She put the letter down right on the desk and ignored the", "Turn back!", "warning.", False),
            ("She laid down the note face up and ignored the", "Come home!", "plea.", False),
            ("He put down the letter on the table and ignored the", "Pay now!", "warning.", False),
            ("She spotted a poster next to the back door and giving the", "Move on!", "command.", False),
            ("He pointed to a sign resting against a wooden post and giving the", "Turn back!", "warning.", False),
            ("He saw a poster across the road and giving the", "Turn back!", "warning.", False),
            ("She ignored the", "Stay back!", "warning, with its first word worn off.", False),
            ("She ignored the", "Keep out!", "warning, which was in dark orange.", False),
            ("She managed to nearly shut the book and ignored the", "Wait here!", "warning.", False),
            ("She chose to not put the letter away and ignored the", "Wait here!", "warning.", False),
            ("Before the young reader closed the book, she ignored the", "Wait here!", "warning.", False),
            ("Until my brother finally shut the book, he ignored the", "Wait here!", "warning.", False),
            ("Neither of them closed the book, and they ignored the", "Wait here!", "warning.", False),
            ("Few readers closed the guidebook, and we ignored the", "Wait here!", "warning.", False),
            ("He reported that Nora put the letter away, but he ignored the", "Wait here!", "warning.", False),
            ("She put the letter away after she ignored the", "Wait here!", "order.", False),
            ("She put the letter down gently right on the desk and ignored the", "Pay today!", "warning.", False),
            ("He set down the tablet carefully and squarely on its stand and ignored the", "Pay today!", "warning.", False),
            ("He laid the note down, face up, and ignored the", "Pay today!", "warning.", False),
            ("She put the letter down here on the table and ignored the", "Pay today!", "warning.", False),
            ("He dropped the open book across his knees and ignored the", "Pay today!", "warning.", False),
            ("She laid the letter down before the king and ignored the", "Pay today!", "warning.", False),
            ("He saw a sign outside and giving the", "Detour ahead!", "warning.", False),
            ("She caught sight of a poster next to the back door and giving the", "Detour ahead!", "warning.", False),
            ("She noticed a sign hanging from a branch of the oak and giving the", "Detour ahead!", "warning.", False),
            ("She ignored the", "Take cover!", "warning, which was in very dark blue.", False),
            ("She ignored the", "Take cover!", "warning, with a few words scraped off.", False),
            ("She ignored the", "Take cover!", "warning, left up there by the builders.", False),
            ("She ignored the", "Take cover!", "warning, which was in reddish brown.", False),
            ("She ignored the", "Take cover!", "warning, which was in two colors.", False),
            ("He passed a sign hanging crookedly over the door and giving the", "Keep out!", "order.", False),
            ("She managed almost to shut the book and ignored the", "Wait here!", "warning.", False),
            ("She managed nearly to shut the book and ignored the", "Wait here!", "warning.", False),
            ("Neither of them moved, and Nora closed the book, ignoring the", "Wait here!", "warning.", False),
            ("Few readers stayed, and Nora closed the book, ignoring the", "Wait here!", "warning.", False),
            ("He reported it, and Nora put the letter away, ignoring the", "Wait here!", "warning.", False),
            ("He wished she had, and Nora closed the book, ignoring the", "Wait here!", "warning.", False),
            ("She wanted to stop, and Nora closed the book, ignoring the", "Wait here!", "warning.", False),
            ("Before the old man closed the book, he ignored the", "Turn back!", "warning.", False),
            ("He put the letter down in the middle of the desk and ignored the", "Pay now!", "warning.", False),
            ("He closed the book, having ignored the", "Turn back!", "warning.", False),
            ("She put the letter away, after she had ignored the", "Pay now!", "order.", False),
            ("She put the letter away because she had obeyed the", "Pay now!", "order.", False),
            ("He closed the manual; he'd already ignored the", "Read this first!", "order.", False),
            ("She laid the card aside, but earlier she ignored the", "Reply by Friday!", "request.", False),
            ("He put the letter away, but first he answered the", "Will you come?", "question.", False),
            ("She put the letter down, stared at it, and ignored the", "Pay now!", "order.", False),
            ("She put the letter away, got it out again, and ignored the", "Pay now!", "order.", False),
            ("She put the notes away, went through them once more, and answered the", "Who gains?", "question.", False),
            ("He partially closed the book and ignored the", "Turn back!", "warning.", False),
            ("He closed the book briefly and ignored the", "Turn back!", "warning.", False),
            ("She managed to partially close the book and ignored the", "Turn back!", "warning.", False),
            ("She shut the book on her thumb and ignored the", "Turn back!", "warning.", False),
            ("She closed the book over two fingers and ignored the", "Turn back!", "warning.", False),
            ("He walked past a sign on the gate and giving the", "Keep out!", "order.", False),
            ("He saw a sign wired to the rail and giving the", "Keep out!", "order.", False),
            ("He had seen another sign in the hall and giving the", "Keep out!", "order.", False),
            ("The boys raced past two old signs on the fence and giving the", "Keep out!", "order.", False),
            ("He stood beside a sign swinging in the wind and giving the", "Keep out!", "order.", False),
            ("She put the letter away and ignored the", "Pay today!",
             "warning after lunch, when she could still see the words.", False),
            ("She folded the note, spread it out again, and ignored the", "Pay today!", "warning.", False),
            ("She put the note down, its words still visible, and ignored the", "Pay today!", "warning.", False),
            ("She laid the letter down, in full view, and ignored the", "Pay today!", "warning.", False),
            ("She set the tablet down carefully and upright on the stand and ignored the", "Pay today!", "warning.", False),
            ("She closed the book insufficiently and ignored the", "Wait here!", "warning.", False),
            ("She explained that her sister had got up and closed the book, ignoring the", "Wait here!", "warning.", False),
            ("She saw a sign just outside and giving the", "Detour ahead!", "warning.", False),
            ("She noticed a sign hanging crookedly just over the door and giving the", "Detour ahead!", "warning.", False),
            ("She saw a sign hanging from the edge of an awning above the door of the shop and giving the",
             "Detour ahead!", "warning.", False),
            ("She saw a plaque mounted high over the door and giving the", "Detour ahead!", "warning.", False),
            ("She ignored the", "Take cover!", "warning, with the last line rubbed out.", False),
            ("She chose to shut the book but left it open and ignored the", "Wait here!", "warning.", False),
            ("She ignored the", "Pay today!", "warning after lunch, when she could still see the lettering.", False),
            ("He laid the letter down, on the table in front of him, and ignored the", "Pay today!", "warning.", False),
            ("He noticed a placard hanging high up above the back door and giving the", "Keep out!", "warning.", False),
            ("She put the letter away after she read it and ignored the", "Pay today!", "warning.", False),
            ("She closed the book, got to her feet, and obeyed the", "Come here!", "order.", False),
            ("She put the book back in its box and obeyed the", "Come here!", "order.", False),
            ("The sergeant walked past the men near the sign and giving the", "Keep out!", "order.", True),
            ("He saw Tom with a sign and giving the", "Keep out!", "order.", True),
            ("He saw her under the sign and giving the", "Keep out!", "order.", True),
            ("He kept waving a sign and giving the", "Keep out!", "order.", True),
            ("She stood by the sign swinging her lamp and giving the", "Keep out!", "order.", True),
            ("She saw a sign beside a guard and giving the", "Keep out!", "order.", True),
            ("She put the letter away, took the key out, and obeyed the", "Wait here!", "order.", False),
            ("She closed the book, in full view of the guard, and obeyed the", "Wait here!", "order.", False),
            ("She noticed a guard standing just outside and giving the", "Wait here!", "warning.", True),
            ("She heard the", "Take cover!", "warning, with the last word drawn out.", True),
            ("She heard the", "Take cover!", "warning after lunch, when she could still hear the words.", True),
            ("She put the letter away, in her pocket, and obeyed the", "Wait here!", "order.", False),
            ("She put the note down, at once, and obeyed the", "Wait here!", "order.", False),
            ("She put the letter back in her pocket and obeyed the", "Come here!", "order.", False),
            ("He laid the note down face down and obeyed the", "Wait here!", "order.", False),
            ("She managed not only to close the book, she obeyed the", "Wait here!", "order.", False),
            ("She threw the letter into the fire and obeyed the", "Wait here!", "order.", False),
            ("After the young reader closed the book, she obeyed the", "Wait here!", "order.", False),
            ("She put the book down, with a sigh, and obeyed the", "Wait here!", "order.", False),
            ("He put down the book gently on the highest shelf and obeyed the", "Wait here!", "order.", False),
            ("She put the book back in her bag and obeyed the", "Wait here!", "order.", False),
            ("She put the letter away as planned and obeyed the", "Wait here!", "order.", False),
            ("She put the book back among the others and obeyed the", "Wait here!", "order.", False),
            ("She threw the letter away and obeyed the", "Wait here!", "order.", False),
            ("She dropped the letter into the bin and obeyed the", "Wait here!", "order.", False),
            ("The driver was leaning against a sign outside and giving the", "Detour ahead!", "warning.", True),
            ("She passed the sign and was giving the", "Detour ahead!", "warning.", True),
            ("She managed to remember to shut the book and obeyed the", "Come here!", "order.", False),
            ("She put the book back on the shelf and obeyed the", "Come here!", "order.", False),
            ("The driver was leaning against a sign and giving the", "Go back!", "warning.", True),
            ("She ignored the", "Go away!", "warning, whose last words her sister had whispered.", True),
            ("She managed to put the letter away and obeyed the", "Run!", "order.", False),
            ("She read the letter from Mr. Vane and ignored the", "Come home!", "order.", False),
            ("He read the sign, and the", "Keep out!", "warning made him pause.", False),
            ("The guard at the gate read a sign on the wall and giving the", "Keep out!", "order.", False),
            ("He was reading the newspaper when the", "Halt!", "order rang out.", True),
            ("The guard was standing by the sign on the gate and giving the", "Keep out!", "order.", True),
            ("She ignored the", "Go away!", "warning, the same words yelled by her sister.", True),
            ("She put the note down, with its words facing her, and ignored the", "Pay now!", "order.", False),
            ("She laid the letter down, right on the table, and ignored the", "Pay now!", "order.", False),
            ("She put the note down, both lines still legible, and ignored the", "Pay now!", "order.", False),
            ("She set the tablet down, still lit, and ignored the", "Pay now!", "order.", False),
            ("She put the note down, between the salt and the pepper, and ignored the", "Pay now!", "order.", False),
            ("She put the book back on the shelf, its cover facing out, and ignored the", "Pay now!", "warning.", False),
            ("She shut the book on her forefinger and ignored the", "Pay now!", "order.", False),
            ("She remarked that her sister had got up and closed the book, ignoring the", "Pay now!", "order.", False),
            ("She shut the book, took another look, and ignored the", "Pay now!", "order.", False),
            ("She saw a sign creaking and giving the", "Keep out!", "order.", False),
            ("She saw a monitor displaying its logo and giving the", "Keep out!", "order.", False),
            ("She was able to see a sign hanging just beyond the door and giving the", "Keep out!", "order.", False),
            ("She called for Alex to look at the sign hanging above the gate and giving the", "Keep out!", "order.", False),
            ("She ignored the", "Pay now!", "order, its second line nearly illegible.", False),
            ("She ignored the", "Pay now!", "order before lunch, when she could still see the words.", False),
            ("She ignored the", "Pay now!", "order when he still could read the letters.", False),
            ("She ignored the", "Pay now!", "order when Lee could still see the lettering.", False),
            ("She ignored the", "Pay now!", "order, with the bottom line faded beyond recognition.", False),
            ("She ignored the", "Pay now!", "order, its top line ripped away.", False),
            ("She ignored the", "Pay now!", "order when she could still make out the lettering.", False),
            ("She ignored the", "Pay now!", "order, which remained visible through the glass.", False),
            ("He shut the book, took another look at the clock, and obeyed the", "Leave now!", "order.", False),
            ("He shut the book on the desk and obeyed the", "Wait here!", "order.", False),
            ("He was rattling a placard and giving the", "Keep out!", "order.", True),
            ("He stood by the placard swinging his keys and giving the", "Keep out!", "order.", True),
            ("She ignored the", "Wait here!", "command after sunset, when Rosa could still hear the words.", True),
            ("She ignored the", "Take cover!", "warning, with the last word drawn out.", True),
            ("She ignored the", "Keep back!", "cry that was too faint to read.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to hear.", True),
            ("She remembered the", "Keep back!", "cry that she had barely been able to read.", False),
            ("She remembered the", "Keep back!", "cry that she had barely been able to hear.", True),
            ("She remembered the", "Keep back!", "cry that she had struggled to read.", False),
            ("She remembered the", "Keep back!", "cry that she had managed to hear.", True),
            ("She ignored the", "Keep back!", "cry that she could no longer read.", False),
            ("She ignored the", "Keep back!", "cry that died away before she could read his lips.", True),
            ("The", "Look out!", "cry that was too smudged to read made her stop.", False),
            ("The", "Look out!", "cry that Leo could no longer read had made him stop earlier.", False),
            ("She saw a sign hanging beside the new guard and giving the", "Stay back!", "order.", False),
            ("She studied a sign hanging beyond the guard and giving the", "Stay back!", "order.", False),
            ("She saw a sign swaying next to the guard and giving the", "Stay back!", "order.", False),
            ("She saw the guard beside the sign leaning forward and giving the", "Stay back!", "order.", True),
            ("She was pointing at a notice and giving the", "Stay back!", "order.", True),
            ("She remembered the", "Keep back!", "cry that was too badly smudged to read.", False),
            ("She remembered the", "Keep back!", "cry that was too badly muffled to hear.", True),
            ("She ignored the", "Keep back!", "cry that was too small for her to read.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to read in the dark.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to read from the porch.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to read by candlelight.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to read without squinting.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to read at a glance.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to read in the fog.", False),
            ("She ignored the", "Keep back!", "cry that was too faint to read from here.", False),
            ("She ignored the", "Keep back!", "cry that was so faint she could barely read it.", False),
            ("She ignored the", "Keep back!", "cry her sister struggled to read clearly.", False),
            ("She ignored the", "Keep back!", "cry that she struggled to read silently.", False),
            ("She ignored the", "Keep back!", "cry that she struggled to read easily.", False),
            ("She ignored the", "Keep back!", "cry that she had barely been able to read aloud at all.", True),
            ("She ignored the", "Keep back!", "cry that she struggled to read out loud.", True),
            ("The", "Help!", "cry was too faint to read across the street.", False),
            ("Captain Vane's last letter to his wife gave the", "Come home!", "order.", False),
            ("The soldier on the poster saluted and gave the", "Join up!", "order.", False),
            ("He passed a sign looming over the guard and giving the", "Keep out!", "order.", False),
            ("The guard waited…the rules gave the", "Halt!", "order.", False),
            ("She ignored the", "Keep back!", "cry that she struggled to read to him.", True),
            ("She ignored the", "Keep back!", "cry that she could barely read over the radio.", False),
            ("The", "Keep back!", "cry that she tried to read under the lamp made her stop.", False),
            ("The", "Keep back!", "cry that was too faint to read from the porch made her stop.", False),
            ("She saw a sign suspended above the guard and giving the", "Keep back!", "order.", False),
            ("She saw a sign dangling from the branch beside the guard and giving the", "Keep back!", "order.", False),
            ("She saw a sign nailed up beside the guard and giving the", "Keep back!", "order.", False),
            ("She saw the guard swaying beside the sign and giving the", "Keep back!", "order.", True),
            ("She was leaning on the placard by the guard and giving the", "Keep back!", "order.", True),
            ("She saw the guard on the poster and giving the", "Keep back!", "order.", False),
            ("The guard on the poster at the gate gave the", "Keep back!", "order.", False),
            ("The guard on the podium at the gate gave the", "Keep back!", "order.", True),
            ("She read the note [it was torn. Still readable!] and ignored the", "Keep back!", "order.", False),
            ("She read the note (it was torn (or so it seemed). Still readable!) and ignored the",
             "Keep back!", "order.", False),
            ("She read the note signed by Sra. Reyes and ignored the", "Keep back!", "order.", False),
            ("She read the note. Then she ignored the", "Keep back!", "order.", True),
            ("She read the note signed by Insp. Éloi and ignored the", "Stay clear!", "order.", False),
            ("She read the letter from Insp. So and ignored the", "Come home!", "order.", False),
            ("She read the note from Rose. She ignored the", "Stay clear!", "order from the guard.", True),
            ("She read the note from Ruth. Then she ignored the", "Stay clear!", "order from the guard.", True),
            ("The", "Stay clear!", "cry was too faint to read in the radio room.", False),
            ("She remembered the", "Stay clear!", "cry that someone had to read quietly to the children.", True),
            ("She remembered the", "Stay clear!", "cry that someone tried to read into the mic.", True),
            ("The guard drawn on the mural just outside the railway station gave the", "Stay clear!", "order.", False),
            ("The guard painted on the inn sign swinging outside gave the", "Stay clear!", "order.", False),
            ("The guard standing on the wall outside gave the", "Stay clear!", "order.", True),
            ("She saw the sign affixed above the guard and giving the", "Stay clear!", "order.", False),
            ("She saw the sign mounted between the guard and the clerk and giving the", "Stay clear!", "order.", False),
            ("She saw the guard leaning against the sign and giving the", "Stay clear!", "order.", True),
            ("She read the notice, and the", "Stay clear!", "order rang out from the foreman's tent.", True),
            ("She read the notice, and the", "Stay clear!", "order echoed across the factory.", True),
            ("She read the notice, and the", "Stay clear!", "order rang out in the courtyard.", True),
            ("She read the notice, and the", "Stay clear!", "order was shouted by Ruth.", True),
            ("She read the note when the", "Stay clear!", "order was shouted by the guard with his face red.", True),
            ("She read the note when the", "Stay clear!", "order rang from the fire escape.", True),
            ("She read the notice, and the", "Stay clear!", "order was shouted in a loud voice.", True),
            ("She read the notice, and the", "Stay clear!", "order rang out above the noise of the engines.", True),
            ("She read the notice, and the", "Stay clear!", "order rang out in her nightmares.", False),
            ("She read the notice, and the", "Stay clear!", "order echoed through the rest of her morning.", False),
            ("She read the verse, and the", "Stay clear!", "order echoed through her childhood.", False),
            ("He read the poster, and the", "Stay clear!", "order was shouted from every hoarding.", False),
        ):
            for opener, closer in MARKS:
                text = f"{lead} {opener}{body}{closer} {tail}"
                spoken = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                          {"type": "NARRATOR", "text": tail}]
                expected = spoken if is_speech else [{"type": "NARRATOR", "text": text}]
                client = get_client(spoken)
                create = client.chat.completions.create
                create.side_effect = [create.return_value, get_client(expected).chat.completions.create.return_value]
                attempts, resolutions = [], []
                with self.subTest(text=text), contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.segment_chunk_adaptively(
                        client, "stub", text, self.params, resolution_sink=resolutions, attempt_sink=attempts)
                    self.assertEqual(expected, [{"type": row["type"], "text": row["text"]} for row in rows])
                    self.assertEqual(["clean"], resolutions)
                    outcomes = ["accepted"] if is_speech else ["quality_rejected", "accepted"]
                    self.assertEqual(outcomes, [attempt["outcome"] for attempt in attempts])
                    if not is_speech:
                        self.assertIn("quote_region_misclassified", attempts[0]["failure_codes"])
                    self.assertTrue(pq.is_completed_prefix_matching(
                        rows, [text], 1, auto_quote_roles=True, segment_controls=self.params,
                        quote_resolutions=[None], resolutions=resolutions, segment_chunk_counts=[len(rows)]))

    def test_relative_clause_after_a_noun_is_not_a_plain_object_ending(self):
        for tail in (" button which the guards had put there.", " sign which the guards had put there.",
                     " label that the guards had put there."):
            with self.subTest(tail=tail):
                self.assertIsNone(pq._AUTO_OBJECT_END.match(tail))
                self.assertIsNotNone(pq._AUTO_LABEL_RELATIVE.match(tail))
        self.assertIsNotNone(pq._AUTO_OBJECT_END.match(" button on the wall."))
        self.assertIsNone(pq._AUTO_UTTERANCE_HEAD.match(" cry-baby"))
        self.assertIsNotNone(pq._AUTO_UTTERANCE_WRITTEN_TAIL.match(" a guard wrote."))
        self.assertTrue(pq._is_auto_utterance_noun("The ", "Help!", " cry die away.", article_start=0))
        self.assertTrue(pq._is_auto_utterance_noun(
            "He yelled the ", "Watch out!", " warning across the yard.", article_start=10))

    def test_step1_keeps_the_voice_with_its_grammatical_subject(self):
        for lead, tail, is_speech in (
            ("Nora read the notice, and the", "order echoed from Captain Mira.", True),
            ("Nora read the notice, and the", "order echoed from the guard wearing a coat.", True),
            ("Nora read the notice, and the", "order rang out from above.", True),
            ("Nora read the notice, and the", "order rang out in the guard's voice.", True),
            ("Nora read the notice, and the", "order echoed from the concourse.", True),
            ("Nora read the notice, and the", "order echoed from the bleachers.", True),
            ("Nora read the notice, and the", "order echoed from every wall.", False),
            ("She remembered the", "cry that he struggled to read to all the children.", True),
            ("She remembered the", "cry that he struggled to read to the children again.", True),
            ("Captain Mira's deputy's orders gave the", "order.", False),
            ("Captain Mira's deputy's daughter gave the", "order.", True),
            ("In the sixth scene all the guards gave the", "order.", False),
            ("On the sixth story all the guards gave the", "order.", True),
            ("Sixth Act gave the", "order.", False),
            ("Captain Mira waited.[12] The checklist gave the", "order.", False),
            ("The guard, a figure on her mural, gave the", "order.", False),
            ("The guard, shown to the door by Nora, gave the", "order.", True),
            ("Nora read the poster, and the", "appeal rang down the street with him.", False),
            ("Nora read the letter.[1] She ignored the", "order.", False),
            ("The guard on the mural that Nora commissioned gave the", "order.", False),
            ("The guard in the mural gallery gave the", "order.", True),
            ("On those signs every guard gave the", "order.", False),
            ("From cover, the guard gave the", "order.", True),
            ("From the cover of the trees, the guard gave the", "order.", True),
            ("The rules Captain Vane wrote every morning gave the", "order.", False),
            ("The rules that Captain Vane had written during the winter gave the", "order.", False),
            ("She saw the sign mounted between the guard and the clerk and painted red and giving the",
             "order.", False),
            ("She saw the guard leaning against the sign and giving the", "order.", True),
            ("The colonel paused.² The checklist gave the", "command.", False),
            ("Table Four gave the", "command.", False),
            ("She read the notice, and the", "order echoed from her past.", False),
            ("She read the notice, and the", "order echoed through the warehouse.", True),
            ("She read the notice, and the", "order was whispered by the guard.", True),
            ("The", "cry was too faint to read from where she stood next to the radio.", False),
            ("She remembered the", "cry that he had to read to the hikers who were waiting outside.", True),
            ("She remembered the", "cry that he had to read, in a whisper, to the children.", True),
        ):
            for opener, closer in MARKS:
                body = "Stay clear!"
                text = f"{lead} {opener}{body}{closer} {tail}"
                speech = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                          {"type": "NARRATOR", "text": tail}]
                narration = [{"type": "NARRATOR", "text": text}]
                client = get_client(speech)
                create = client.chat.completions.create
                create.side_effect = [create.return_value, get_client(narration).chat.completions.create.return_value]
                attempts = []
                with self.subTest(text=text), contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.segment_chunk_adaptively(client, "stub", text, self.params, attempt_sink=attempts)
                    self.assertEqual(speech if is_speech else narration,
                                     [{key: row[key] for key in ("type", "text")} for row in rows])
                    self.assertEqual(["accepted"] if is_speech else ["quality_rejected", "accepted"],
                                     [attempt["outcome"] for attempt in attempts])

    @given(marks=st.sampled_from(MARKS),
           heads=st.sampled_from((("guard", "poster"), ("sergeant", "notice"), ("stairwell", "sign"))),
           detail=st.sampled_from(("beside her", "with the red ribbon", "near the gate")))
    @example(marks='""', heads=("guard", "poster"), detail="with the red ribbon")
    def test_sound_source_head_survives_a_trailing_description(self, marks, heads, detail):
        lead, body = "Nora read the notice, and the", "Stand clear!"
        for head, spoken in zip(heads, (True, False), strict=True):
            tail = f"order echoed from the {head} {detail}."
            text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
            speech = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                      {"type": "NARRATOR", "text": tail}]
            narration = [{"type": "NARRATOR", "text": text}]
            client = get_client(speech)
            create = client.chat.completions.create
            create.side_effect = [create.return_value, get_client(narration).chat.completions.create.return_value]
            attempts = []
            with contextlib.redirect_stdout(io.StringIO()):
                rows = tp.segment_chunk_adaptively(client, "stub", text, self.params, attempt_sink=attempts)
            self.assertEqual(speech if spoken else narration, [
                {"type": row["type"], "text": row["text"]} for row in rows])
            self.assertEqual(["accepted"] if spoken else ["quality_rejected", "accepted"],
                             [attempt["outcome"] for attempt in attempts])

    @given(marks=st.sampled_from(MARKS),
           owner=st.sampled_from(("Colonel Álvarez", "Captain Élian de Vane", "Commander Isla van Bergen")),
           heads=st.sampled_from((("rules", "daughter"), ("instructions", "guard"), ("regulations", "sister"))))
    @example(marks='""', owner="Colonel Álvarez", heads=("instructions", "daughter"))
    def test_the_possessed_noun_controls_the_order(self, marks, owner, heads):
        for head, role in zip(heads, ("NARRATOR", None), strict=True):
            self.assert_reading(f"{owner}’s {head} gave the", "Stay clear!", "order.", marks, role)

    @given(marks=st.sampled_from(MARKS), title=st.sampled_from(("Captain", "Colonel", "Queen")),
           particle=st.sampled_from(("", "ben ", "dos ", "della ", "op den ", "ibn ", "van der ")),
           kin=st.sampled_from(("", "wife’s ", "sergeant’s ", "father’s clerk’s ")),
           heads=st.sampled_from((("rules", "daughter"), ("will", "sergeant"), ("letter", "brother"))))
    @example(marks='""', title="Captain", particle="", kin="wife’s ", heads=("rules", "sergeant"))
    @example(marks='""', title="Captain", particle="", kin="", heads=("will", "sergeant"))
    def test_the_noun_after_the_last_owner_controls_the_order(self, marks, title, particle, kin, heads):
        for head, role in zip(heads, ("NARRATOR", None), strict=True):
            self.assert_reading(f"{title} {particle}Vane’s {kin}{head} gave the", "Stay clear!", "order.", marks, role)

    def test_a_text_keeps_its_words_when_a_person_stands_nearby(self):
        for lead, role in (
            ("The guard captain's rules gave the", "NARRATOR"), ("The guard captain gave the", None),
            ("Captain Vane nodded at Nora's brother and gave the", None), ("Captain Vane's sergeant gave the", None),
            ("Captain Vane in Nora's coat gave the", None), ("Captain Vane knew Nora's signs and gave the", None),
            ("The rules Captain Vane wrote at dawn gave the", "NARRATOR"), ("The rules Captain Vane wrote for the guard gave the", "NARRATOR"),
            ("What the captain wrote for the guard gave the", "NARRATOR"), ("The code Captain Vane used at sea gave the", "NARRATOR"),
            ("The day Captain Vane came home the sergeant gave the", None), ("The sergeant Captain Vane hired at dawn gave the", None),
            ("The captain left, though the rules, as ever, gave the", "NARRATOR"), ("The captain left, though the rule, as ever, gave the", "NARRATOR"), ("The captain left, and Nora's rules, as ever, gave the", "NARRATOR"),
            ("The captain left, and all the rules, as ever, gave the", "NARRATOR"), ("The captain left, and the night rules, as ever, gave the", "NARRATOR"),
            ("The captain left -- the rules, as ever, gave the", "NARRATOR"), ("The captain left, but the colonel, as ever, gave the", None),
            ("The captain rose, and that same evening, his hand raised, gave the", None),
            ("The captain, his coat open, the wind in his hair, gave the", None),
            ("The captain, drawn by the noise, gave the", None), ("The captain, drawn on the poster, gave the", "NARRATOR"),
            ("On the poster two soldiers gave the", "NARRATOR"), ("On the poster many soldiers gave the", "NARRATOR"),
            ("The guard on the mural Nora commissioned gave the", "NARRATOR"),
            ("Sixth Rule gave the", "NARRATOR"), ("Directive Four gave the", "NARRATOR"),
            ("The captain waited.† The rules gave the", "NARRATOR"), ("The captain waited.[2] The rules gave the", "NARRATOR"),
            ("The rules fell.† The captain gave the", None),
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], role)
        for tail, role in (
            ("cry was too faint to read out there.", "NARRATOR"), ("cry was too faint to read out past the wall.", "NARRATOR"),
            ("cry was too sad to read out.", None), ("cry was too sad to read out again.", None),
            ("cry was too sad to read out slowly.", None), ("cry was too sad to read out to the class.", None),
            ("cry was too sad to read out without a pause.", None),
            ("cry was difficult for him to read.", "NARRATOR"), ("cry was hard for the guard to read.", "NARRATOR"),
            ("cry was so faint that no one could read it.", "NARRATOR"),
        ):
            with self.subTest(tail=tail):
                self.assert_reading("The", "Help!", tail, MARKS[0], role)
        for source, role in (("background", "NARRATOR"), ("foreground", "NARRATOR"), ("fairground", None)):
            with self.subTest(source=source):
                self.assert_reading("He read the poster, and the", "Join up!", f"appeal echoed from the {source}.", MARKS[0], role)

    def test_a_speaker_keeps_the_order_across_an_ordinary_aside_or_clause(self):
        for lead in (
            "The captain stopped when the bell rang and gave the", "The captain waited because the road was blocked and gave the",
            "The captain rose though the deck was slick and gave the", "The captain, when the fog lifted, as ever, gave the",
            "The captain, after the drills, as ever, gave the", "The captain rested after the drills and gave the",
            "The captain rose, and all at once, without a word, gave the", "The captain rose, and either way, as ever, gave the",
            "The captain rose, and to Nora's surprise, without a word, gave the",
            "The captain checked the ropes, the sails, and gave the", "The captain took his hat and Nora's coat and gave the",
            "Captain Vane struck Nora's bell and gave the", "Captain Vane blew Nora's whistle and gave the",
            "The captain takes Nora's arm and gives the", "The captain who's on duty gave the",
            "The captain, his eyes on the map, gave the", "The captain, one hand on the book, gave the",
            "The guard, the nerves, as ever, gave the",
            "Nora, her eyes on the page, gave the", "The captain, a blot on the page, gave the",
            "On the first step the captain gave the", "In the second phase the captain gave the",
            "On the third level the captain gave the", "In the first exercise the captain gave the",
            "The Sunday Nora came home the captain gave the", "The dawn he arrived the captain gave the",
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], None)
        for tail in ("cry was too hard for him to read aloud.", "cry was hard for Nora to read to the crew.",
                     "cry was too sad to read out twice.", "cry was too sad to read out in public."):
            with self.subTest(tail=tail):
                self.assert_reading("The", "Help!", tail, MARKS[0], None)
        self.assertFalse(pq._has_auto_fronted_text("In the sixth scene lamps"))

    def test_a_text_keeps_the_order_in_nearby_wordings(self):
        for lead in (
            "All the rules Captain Vane wrote gave the", "Everything Captain Vane wrote gave the", "Rules Captain Vane wrote gave the",
            "The rules Nora's father wrote gave the", "The rules Captain Vane's clerk wrote gave the",
            "The rules Captain Vane himself wrote gave the", "The rules Captain Vane taught us gave the",
            "The rules Captain Vane would write gave the", "The rules Captain Vane wrote when he was young gave the",
            "The rules Captain Vane wrote before Christmas gave the",
            "The captain left, since the rules, as ever, gave the", "The captain left, as the rules, as ever, gave the",
            "The captain left, and three rules, as ever, gave the", "The captain left, and only the rules, as ever, gave the",
            "The guard, painted across the wall, gave the", "The guard, printed on the back of the page, gave the",
            "The guard, seen on the poster, gave the", "In the opening scene the captain gave the",
            "In the thirtieth scene the captain gave the", "The captain waited.[1][2] The rules gave the",
            "The captain waited…† The rules gave the",
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], "NARRATOR")
        for tail in ("cry was hard for the old guard to read.", "cry was hard for most people to read.",
                     "cry was so faint that none of the men could read it.", "cry was so faint that not even Nora could read it."):
            with self.subTest(tail=tail):
                self.assert_reading("The", "Help!", tail, MARKS[0], "NARRATOR")
        for source, role in (("Christmas", "NARRATOR"), ("Genesis", "NARRATOR"), ("Captain Vane", None)):
            with self.subTest(source=source):
                self.assert_reading("He read the poster, and the", "Join up!", f"appeal echoed from {source}.", MARKS[0], role)

    @given(marks=st.sampled_from(MARKS), speaker=st.sampled_from(("The captain", "Major Finch", "The old sergeant")),
           opener=st.sampled_from(("although", "because", "since", "though", "when", "where")),
           noun=st.sampled_from(("bells", "guidelines", "orders", "rules")),
           verb=st.sampled_from(("changed", "fell", "rang", "stopped")))
    @example(marks='""', speaker="The captain", opener="when", noun="bells", verb="rang")
    def test_only_a_noun_without_its_own_verb_takes_the_order(self, marks, speaker, opener, noun, verb):
        for lead, role in ((f"{speaker} waited {opener} the {noun} {verb} and gave the", None),
                           (f"{speaker} waited, {opener} the {noun}, as ever, gave the", "NARRATOR")):
            self.assert_reading(lead, "Stay clear!", "order.", marks, role)

    def test_a_speaker_keeps_the_order_after_an_owned_thing_a_deed_or_a_real_wall(self):
        for lead in (
            "The car Nora drove stopped when the guard gave the", "Everything Nora planned changed when the captain gave the",
            "The letter Nora wrote burned while the captain gave the", "The boat Nora boarded sank before the captain gave the",
            "The song Nora sang ended as the captain gave the", "The horses Captain Vane bought ran until the guard gave the",
            "The gate Nora painted closed because the guard who waited gave the",
            "Volunteers Captain Vane hired gave the", "One of the men Captain Vane trained gave the", "The men Captain Vane and Nora trained gave the",
            "The way Nora told it the captain gave the",
            "In his final act Captain Vane gave the", "In a last act of defiance the captain gave the", "In the last act of the war the captain gave the",
            "In the last line the sergeant gave the", "From the next table the captain gave the", "In the next lesson the coach gave the",
            "In the first lesson Ada gave the",
            "The sentry, visible on the wall, gave the", "The guard, seen on the outer wall, gave the", "The guard (visible on the wall) gave the",
            "The captain, drawn to the figure in the painting, gave the",
            "The captain rose, and before the drills, as ever, gave the", "The captain who led us, after the drills, as ever, gave the",
            "The captain nodded, and all the while, without a pause, gave the", "The captain nodded, and all of the night, as ever, gave the",
            "The captain, when the rain stopped us, as ever, gave the",
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], None)
        for source in ("guard who waited outside", "crowd by the noticeboard", "soldier with a red scarf"):
            with self.subTest(source=source):
                self.assert_reading("He read the poster, and the", "Join up!", f"appeal rang out from the {source}.", MARKS[0], None)
        for tail in ("cry was tough to read aloud.", "cry was too sad to read to the jury.", "cry was so sad that neither girl could read it out loud.",
                     "cry was too sad for her to read it out.", "cry was too sad to read out last night."):
            with self.subTest(tail=tail):
                self.assert_reading("The", "Help!", tail, MARKS[0], None)

    def test_a_text_keeps_the_order_behind_a_person_a_date_or_an_adjective(self):
        for lead in (
            "The captain left, though the ground rules, as ever, gave the", "The captain left, because the framed rules, as ever, gave the",
            "The captain left, and three old posted rules, as ever, gave the", "The captain left, and Nora's old ground rules, as ever, gave the",
            "The captain left, and the rules for Christmas, as ever, gave the", "The captain left, but the orders of the day, as ever, gave the",
            "The captain left, and once again the rules, as ever, gave the", "The captain left, until the rules, as ever, gave the",
            "Captain delos Santos's rules gave the", "The rules Nora wrote as she waited gave the", "The rules Nora wrote as a cadet gave the",
            "The rules Captain Vane and Nora wrote gave the", "The rules Captain Vane did not write gave the", "The rules Captain Vane keeps gave the",
            "One of the rules Captain Vane wrote gave the", "Something Captain Vane wrote gave the",
            "In the last act of the opera the captain gave the", "In the previous scene the captain gave the", "In the last two scenes the captain gave the",
            "The captain, carved on the wall, gave the", "The captain, sketched on the page, gave the", "The captain, drawn to scale on the page, gave the",
            "The guard, painted red across the wall, gave the",
            "The captain left, once the rules, as ever, gave the",
            "The captain (a face on the poster) gave the", "The captain waited.‖ The rules gave the",
        ):
            with self.subTest(lead=lead):
                self.assert_reading(lead, "Halt!", "order.", MARKS[0], "NARRATOR")
        for source in ("captain who appeared on the poster", "soldier that the poster showed", "guard who stood in the painting",
                       "captain at the bottom of the page", "guard near the edge of the poster", "hall that the letter described",
                       "soldier with a rifle behind him in the photograph"):
            with self.subTest(source=source):
                self.assert_reading("He read the poster, and the", "Join up!", f"appeal echoed from the {source}.", MARKS[0], "NARRATOR")
        for tail in ("cry had been hard to read.", "cry was made hard to read by the rain.", "cry was so faint that only the captain could read it.",
                     "cry was so faint that most of us could not read it.",
                     "cry was so faint that everyone struggled to read it.",
                     "cry was tough to read."):
            with self.subTest(tail=tail):
                self.assert_reading("The", "Help!", tail, MARKS[0], "NARRATOR")

    @given(marks=st.sampled_from(MARKS), owner=st.sampled_from(("Nora", "Captain Vane", "her brother")),
           thing=st.sampled_from(("bell", "boat", "car", "rules")), own=st.sampled_from(("bought", "found", "lost", "wrote")),
           verb=st.sampled_from(("burned", "changed", "fell", "vanished")),
           opener=st.sampled_from(("after", "as", "because", "before", "when", "while")),
           speaker=st.sampled_from(("the captain", "Major Finch", "the old sergeant")))
    @example(marks='""', owner="Nora", thing="car", own="found", verb="vanished", opener="when", speaker="the captain")
    def test_an_owned_thing_gives_the_order_only_without_a_verb_of_its_own(self, marks, owner, thing, own, verb, opener, speaker):
        for lead, role in ((f"The {thing} {owner} {own} {verb} {opener} {speaker} gave the", None),
                           (f"The {thing} {owner} {own} {opener} {speaker} slept gave the", "NARRATOR")):
            self.assert_reading(lead, "Stay clear!", "order.", marks, role)

    def test_saved_button_reading_from_before_the_relative_rule_can_resume(self):
        text = """Nora chose the "Stop! don't start" button which lit in red."""
        rows = [{"type": "NARRATOR", "text": "Nora chose the"}, {"type": "SPOKEN", "text": "Stop! don't start"},
                {"type": "NARRATOR", "text": "button which lit in red."}]
        self.assertTrue(pq.is_completed_prefix_matching(
            rows, [text], 1, auto_quote_roles=True, segment_controls=self.params,
            quote_resolutions=[None], resolutions=["clean"], segment_chunk_counts=[len(rows)]))
        # The mark after 8 can close the speech or mean inches; strict pairing retains the earlier reading too.
        strict_text = "Nora chose the “Stop! don't start” button which lit in red.\n\n“It was 8”\n\n“Then it broke,” Tom said."
        for earlier, role in ((False, "NARRATOR"), (True, None)):
            with self.subTest(earlier=earlier):
                analysis = next(pq.iter_chunk_quote_analyses(
                    [strict_text], auto_quote_roles=True, earlier_reading=earlier))
                self.assertTrue(analysis["auto_quote_unverified"])
                self.assertEqual((15, 33, role), analysis["auto_quote_spans"][0])

    def test_saved_single_quote_presegmented_cry_checkpoint_resumes(self):
        c1 = ("He paused near the wooden gate, took a deep breath, listened to the wind in the pines, "
              "checked the latch on the iron door, looked down the empty lane, and stepped inside the dark hall.")
        c1_rows = [{"type": "NARRATOR", "text": c1.replace(" empty ", " ")}]
        for left, right in (("'", "'"), ("‘", "’")):
            c0 = f'She heard the {left}Help!{right} cry from the hall. "Who is there?" she asked.'
            c0_rows = [
                {"type": "NARRATOR", "text": f"She heard the {left}Help!{right} cry from the hall."},
                {"type": "SPOKEN", "text": "Who is there?"},
                {"type": "NARRATOR", "text": "she asked."},
            ]
            with self.subTest(marks=left + right):
                earlier = next(pq.iter_chunk_quote_analyses([c0], auto_quote_roles=True, earlier_reading=True))
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", c0, earlier)[1])
                qres = tp.get_step1_quote_resolutions([c0, c1], self.params)
                self.assertEqual([None, None], qres)
                self.assertTrue(pq.is_completed_prefix_matching(
                    c0_rows + c1_rows, [c0, c1], 2, auto_quote_roles=True, segment_controls=self.params,
                    quote_resolutions=qres, resolutions=["quote_presegmented", "clean"],
                    segment_chunk_counts=[len(c0_rows), len(c1_rows)]))

    def test_saved_narration_and_new_speech_both_resume(self):
        text = 'She heard the "Help!" cry which burst from the doorway.'
        previous = pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES
        analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=previous))
        self.assertEqual([(14, 20, "NARRATOR")], analysis["auto_quote_spans"])
        for rows in ([{"type": "NARRATOR", "text": text}],
                     [{"type": "NARRATOR", "text": "She heard the"}, {"type": "SPOKEN", "text": "Help!"},
                      {"type": "NARRATOR", "text": "cry which burst from the doorway."}]):
            with self.subTest(rows=rows):
                self.assertTrue(pq.is_completed_prefix_matching(rows, [text], 1, auto_quote_roles=True))
                self.assertTrue(pq.is_completed_prefix_matching(
                    rows, [text], 1, auto_quote_roles=True, segment_controls=self.params,
                    quote_resolutions=[None], resolutions=["clean"], segment_chunk_counts=[len(rows)]))

    @given(marks=st.sampled_from(MARKS), body=st.sampled_from(("Help!", "Why?", "I can hear you.", "Stop！")),
           head=st.sampled_from(("cry", "shout", "call", "scream", "whisper", "murmur", "thought", "reply")),
           tail=st.sampled_from((".", " from the hall.", " she gave.", " that came from upstairs.")))
    @example(marks='""', body="Help!", head="cry", tail=" which burst from the doorway.")
    def test_changing_the_head_and_attachment_preserves_both_readings(self, marks, body, head, tail):
        self.assert_reading("She heard the", body, head + tail, marks, None)

    @given(marks=st.sampled_from(MARKS), lead=st.sampled_from(("She ignored the", "She remembered the")),
           place=st.sampled_from(("at a distance", "in the dark", "under the lamp", "behind the ivy",
                                  "across the street", "even up close", "in the radio room",
                                  "through the telephone booth window")))
    @example(marks='""', lead="She ignored the", place="in the dark")
    @example(marks='""', lead="She ignored the", place="in the radio room")
    @example(marks='""', lead="She ignored the", place="out of focus")
    def test_a_reading_adjunct_keeps_the_reading_object(self, marks, lead, place):
        for verb, role in (("read", "NARRATOR"), ("hear", None)):
            self.assert_reading(lead, "Keep back!", f"cry that was too faint to {verb} {place}.", marks, role)
        for spoken_tail in (
            " that she could barely read aloud.",
            " that she struggled to read out loud.",
            " that she struggled to read out.",
            " that she struggled to read to him.",
            " that she struggled to read loudly.",
            " that she could barely read over the radio.",
            " that she could barely read over the intercom.",
            " that she could barely read over the speaker.",
            " that she struggled to read in a whisper.",
            " that she struggled to read slowly aloud.",
            " that someone had to read quietly to the children.",
            " that someone had to read slowly to the tourists.",
            " that someone tried to read into the mic.",
        ):
            self.assertFalse(pq._has_auto_readability_clause(spoken_tail), spoken_tail)

    @given(marks=st.sampled_from(MARKS))
    @example(marks='""')
    def test_step1_preserves_spoken_orders_around_text_and_asides(self, marks):
        body = "Stand clear!"
        for lead, tail, spoken in (
            ("The guard who’s there gave the", "order.", True),
            ("Captain Fielding de Vries's daughter gave the", "order.", True),
            ("Captain Fielding de Vries's regulations gave the", "order.", False),
            ("The dawn Nora left Captain Mira gave the", "order.", True),
            ("The guard that Mira trained in winter before the thaw gave the", "order.", True),
            ("The regulations that Mira wrote in winter before the thaw gave the", "order.", False),
            ("The guard, the lights in her eyes, the nerves, finally gave the", "order.", True),
            ("Nora waited; the circulars, as usual, gave the", "order.", False),
            ("Nora finished reading before the midday regulations, as usual, gave the", "order.", False),
            ("Nora read the notice, and the", "order was shouted from the background.", True),
            ("Nora read the notice, and the", "order echoed from the background.", False),
            ("Nora read the notice, and the", "order echoed from the guard behind the noticeboard.", True),
            ("Nora read the notice, and the", "order echoed from the guard that waited.", True),
            ("Nora read the notice, and the", "order echoed from the poster beside the guard.", False),
            ("Nora read the notice, and the", "order rang out in Mira's voice.", True),
            ("Nora read the notice, and the", "order echoed in the voice of her late father.", False),
            ("Nora read the notice, and the", "order echoed from every doorway.", True),
            ("Nora read the notice, and the", "order echoed from every wall.", False),
            ("She remembered the", "cry that he tried to read out over the din.", True),
            ("She remembered the", "cry that he tried to read, out loud, to the class.", True),
            ("She remembered the", "cry that he had to read to the children again tomorrow.", True),
            ("She remembered the", "cry that he had to read to both of the children.", True),
            ("The", "cry was hard for the children to read aloud to the crowd.", True),
            ("The", "cry was hard for the children to read under the lamp.", False),
            ("The", "cry was too faded to read out behind the barn in the dark.", False),
            ("In the twenty-first scene the guard gave the", "order.", False),
            ("In scene thirteen the guard gave the", "order.", False),
            ("In the sixth scene guards gave the", "order.", False),
            ("On the thirtieth story the guard gave the", "order.", True),
            ("In the second story of the tower the guard gave the", "order.", True),
            ("In the third phase of the drill the guard gave the", "order.", True),
            ("On the second stage all the actors gave the", "order.", True),
            ("The guard, painted in watercolor on the poster, gave the", "order.", False),
            ("The guard (a figure on her mural) gave the", "order.", False),
            ("The captain (his eyes on the map) gave the", "order.", True),
            ("The guard, shown to his seat by Nora, gave the", "order.", True),
            ("Captain Mira waited.[12][13] The checklist gave the", "order.", False),
            ("The posters peeled away.[12] Captain Mira gave the", "order.", True),
        ):
            text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
            speech = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                      {"type": "NARRATOR", "text": tail}]
            narration = [{"type": "NARRATOR", "text": text}]
            client = get_client(speech)
            create = client.chat.completions.create
            create.side_effect = [create.return_value, get_client(narration).chat.completions.create.return_value]
            attempts = []
            with contextlib.redirect_stdout(io.StringIO()):
                rows = tp.segment_chunk_adaptively(client, "stub", text, self.params, attempt_sink=attempts)
                self.assertEqual(speech if spoken else narration,
                                 [{key: row[key] for key in ("type", "text")} for row in rows], text)
                self.assertEqual(["accepted"] if spoken else ["quality_rejected", "accepted"],
                                 [attempt["outcome"] for attempt in attempts], text)
                if not spoken:
                    self.assertIn("quote_region_misclassified", attempts[0]["failure_codes"], text)

    def test_step1_keeps_quote_evidence_attached_to_its_clause(self):
        body = "Stay close!"
        for marks in MARKS:
            for lead, tail, spoken in (
                ("The goalie Nora met after practice gave the", "order.", True),
                ("The directions Nora wrote after practice gave the", "order.", False),
                ("The guard I trained before breakfast after sunset gave the", "order.", True),
                ("The instructions I wrote before breakfast after sunset gave the", "order.", False),
                ("The guard that Mira trained after the holidays gave the", "order.", True),
                ("The instructions that Mira wrote after the holidays gave the", "order.", False),
                ("The guard waited while the wind blew and gave the", "order.", True),
                ("The guard waited while the printed rules gave the", "order.", False),
                ("The guard waited while the posters flapped and gave the", "order.", True),
                ("The", "cry was hard for the children in the back row to read.", False),
                ("The", "cry was hard for the children in the back row to read aloud.", True),
                ("She remembered the", "cry that Mira tried to read to some of the children.", True),
                ("She remembered the", "cry that Mira tried to read to the end and memorize.", False),
                ("The", "cry was hard for the new guard to read out of breath to the crew.", True),
                ("The", "cry was hard for the new guard to read out of the damaged handbook.", False),
                ("In the one hundred and first scene the guard gave the", "order.", False),
                ("In scene xiv the guard gave the", "order.", False),
                ("In the second step of the printed directions the guard gave the", "order.", False),
                ("On the second step of the staircase the guard gave the", "order.", True),
                ("In row twelve of the printed table the guard gave the", "order.", False),
                ("In row twelve of the stadium the guard gave the", "order.", True),
                ("The guard [sketched in charcoal on the poster] gave the", "order.", False),
                ("The guard (drawn carefully (in blue) on the poster) gave the", "order.", False),
                ("The guard (her portrait on the poster behind her) gave the", "order.", True),
                ("The guard, visible on the wall above the gate, gave the", "order.", True),
                ("The guard, painted across the wall, gave the", "order.", False),
                ("The ranger [sketched (in blue ink) across the mural] gave the", "order.", False),
                ("The ranger [her hands stained with blue ink] gave the", "order.", True),
                ("Captain Ellis van der Meer's assistant gave the", "order.", True),
                ("Captain Ellis van der Meer's instructions gave the", "order.", False),
                ("Tess folded the notice, and the", "order was shouted from Nora.", True),
                ("Tess folded the notice, and the", "order echoed from Exodus.", False),
                ("Nora folded the notice, and the", "order echoed from Nora.", True),
                ("Nora folded the notice, and the", "order echoed from her memory.", False),
                ("Tess folded the notice, and the", "order was shouted in the volunteer's voice.", True),
                ("Tess folded the notice, and the", "order was shouted from the background of the illustration.", False),
                ("The placards fell silent...†[1] Captain Nora gave the", "order.", True),
                ("Captain Nora fell silent...†[1] The placards gave the", "order.", False),
            ):
                with self.subTest(marks=marks, lead=lead, tail=tail):
                    text = f"{lead} {marks[0]}{body}{marks[1]} {tail}"
                    spoken_rows = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": body},
                                   {"type": "NARRATOR", "text": tail}]
                    narration = [{"type": "NARRATOR", "text": text}]
                    client = get_client(spoken_rows)
                    client.chat.completions.create.side_effect = [
                        client.chat.completions.create.return_value, get_client(narration).chat.completions.create.return_value,
                    ]
                    attempts = []
                    with contextlib.redirect_stdout(io.StringIO()):
                        rows = tp.segment_chunk_adaptively(client, "stub", text, self.params, attempt_sink=attempts)
                    self.assertEqual(spoken_rows if spoken else narration,
                                     [{key: row[key] for key in ("type", "text")} for row in rows])
                    self.assertEqual(["accepted"] if spoken else ["quality_rejected", "accepted"],
                                     [attempt["outcome"] for attempt in attempts])
                    if not spoken:
                        self.assertIn("quote_region_misclassified", attempts[0]["failure_codes"])
