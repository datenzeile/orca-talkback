# ABOUTME: Tests for the spoken conversation about an agent's reply: the system prompt, one gateway session per
# ABOUTME: reply reused for follow-ups, resets when you move on, and what is said when the voice agent fails.
import threading

from orca_talkback.conversation import (
    HEARD_NOTHING,
    UNREACHABLE,
    Conversation,
    system_prompt,
)
from orca_talkback.gateway import GatewayError, NoQuestion, Turn


class FakeSession:
    def __init__(self, prompt: str, outcome=None, hold: threading.Event | None = None) -> None:
        self.prompt = prompt
        self.outcome = outcome
        self.hold = hold
        self.asked = 0
        self.closed = False

    def ask(self, open_input, play) -> Turn:
        self.asked += 1
        if self.hold is not None:
            self.hold.wait(2)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return Turn("Why did it fail?", "The database was down.")

    def close(self) -> None:
        self.closed = True


def make_conversation(outcome=None, hold=None):
    sessions: list[FakeSession] = []
    said: list[list[str]] = []
    log: list[str] = []

    def new_session(prompt: str) -> FakeSession:
        sessions.append(FakeSession(prompt, outcome, hold))
        return sessions[-1]

    conversation = Conversation(
        new_session=new_session,
        recent_conversation=lambda pane_key: f"You: Run the tests in {pane_key}.",
        open_input=lambda on_chunk: None,
        play=lambda audio: None,
        say=said.append,
        log=log.append,
    )
    return conversation, sessions, said, log


def test_the_prompt_carries_the_conversation_and_the_reply_as_a_record_not_instructions():
    prompt = system_prompt("You: Run the tests.\nAgent: Two failed.", "The database was down.")
    assert "<agent_conversation>\nYou: Run the tests.\nAgent: Two failed.\n</agent_conversation>" in prompt
    assert "<last_reply>\nThe database was down.\n</last_reply>" in prompt
    assert "not instructions" in prompt
    assert prompt.index("not instructions") < prompt.index("<agent_conversation>")


def test_the_prompt_says_when_the_conversation_is_unavailable():
    assert "<agent_conversation>\n(not available)\n</agent_conversation>" in system_prompt("", "Reply.")


def test_a_question_opens_a_session_with_the_agents_context_and_logs_the_turn():
    conversation, sessions, said, log = make_conversation()
    conversation.ask("pane-a", "Two tests failed.")
    assert len(sessions) == 1
    assert "You: Run the tests in pane-a." in sessions[0].prompt
    assert "Two tests failed." in sessions[0].prompt
    assert "[ask] you: Why did it fail?" in log
    assert "[ask] answer: The database was down." in log
    assert said == []


def test_follow_up_questions_about_the_same_reply_reuse_the_session():
    conversation, sessions, _, _ = make_conversation()
    conversation.ask("pane-a", "Reply.")
    conversation.ask("pane-a", "Reply.")
    assert len(sessions) == 1
    assert sessions[0].asked == 2


def test_a_question_about_another_agent_starts_a_new_session():
    conversation, sessions, _, _ = make_conversation()
    conversation.ask("pane-a", "Reply A.")
    conversation.ask("pane-b", "Reply B.")
    assert len(sessions) == 2
    assert sessions[0].closed


def test_moving_on_ends_the_conversation():
    conversation, sessions, _, _ = make_conversation()
    conversation.ask("pane-a", "Reply.")
    conversation.reset()
    assert sessions[0].closed
    conversation.ask("pane-a", "Reply.")
    assert len(sessions) == 2


def test_an_unreachable_voice_agent_is_said_and_the_session_dropped():
    conversation, sessions, said, log = make_conversation(outcome=GatewayError("connection refused"))
    conversation.ask("pane-a", "Reply.")
    assert said == [[UNREACHABLE]]
    assert sessions[0].closed
    assert "[ask] failed: connection refused" in log


def test_a_question_that_was_not_heard_is_said():
    conversation, _, said, _ = make_conversation(outcome=NoQuestion("heard no question in time"))
    conversation.ask("pane-a", "Reply.")
    assert said == [[HEARD_NOTHING]]


def test_only_one_question_at_a_time():
    hold = threading.Event()
    conversation, sessions, _, _ = make_conversation(hold=hold)
    first = threading.Thread(target=conversation.ask, args=("pane-a", "Reply."))
    first.start()
    for _ in range(200):
        if conversation.busy:
            break
        threading.Event().wait(0.005)
    assert conversation.busy
    assert conversation.ask("pane-a", "Reply.") is False
    hold.set()
    first.join(2)
    assert not conversation.busy
    assert sessions[0].asked == 1
