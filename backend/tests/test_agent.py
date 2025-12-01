import pytest
from livekit.agents import AgentSession, inference, llm

from agent import ImprovHost


def _llm() -> llm.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


@pytest.mark.asyncio
async def test_intro() -> None:
    """Evaluation of the agent's intro."""
    async with (
        _llm() as llm,
        AgentSession(llm=llm) as session,
    ):
        await session.start(ImprovHost())

        # Run an agent turn following the user's greeting
        result = await session.run(user_input="Hello")

        # Evaluate the agent's response for intro
        await (
            result.expect.next_event()
            .is_message(role="assistant")
            .judge(
                llm,
                intent="""
                Welcomes the user to "Improv Battle" and asks for their name.
                """,
            )
        )

        # Ensures there are no function calls or other unexpected events
        result.expect.no_more_events()


@pytest.mark.asyncio
async def test_scenario_generation() -> None:
    """Evaluation of the agent's ability to start a round with a scenario."""
    async with (
        _llm() as llm,
        AgentSession(llm=llm) as session,
    ):
        await session.start(ImprovHost())

        # Simulate user providing name
        result = await session.run(user_input="My name is Test Player")

        # The agent might ask if ready. Let's reply yes just in case, or check if it gave a scenario.
        # Since the previous run showed it asking "are you ready?", we should handle that.
        
        # We can just run another turn saying "I'm ready"
        result = await session.run(user_input="I'm ready!")

        # Evaluate the agent's response for starting the first round
        await (
            result.expect.next_event()
            .is_message(role="assistant")
            .judge(
                llm,
                intent="""
                Starts the first round by giving a scenario.
                The scenario should assign a role to the player.
                """,
            )
        )

        # Ensures there are no function calls or other unexpected events
        result.expect.no_more_events()
