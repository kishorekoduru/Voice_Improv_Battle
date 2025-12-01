import logging
import json
import os
import random
import asyncio
from typing import Annotated, Dict, Any, List, Optional
from datetime import datetime

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext
)
from livekit.agents.llm import ChatMessage, ChatContext
from livekit.plugins import murf, silero, google, deepgram
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("improv-agent")

load_dotenv(".env.local")

# Load scenarios
try:
    with open("scenarios.json", "r") as f:
        SCENARIOS = json.load(f)
except FileNotFoundError:
    SCENARIOS = [
        {"scenario": "You are a barista who has to tell a customer that their latte is actually a portal to another dimension.", "role": "Barista"}
    ]

class ImprovState:
    def __init__(self):
        self.player_name: Optional[str] = None
        self.current_round: int = 0
        self.max_rounds: int = 3
        self.rounds: List[Dict[str, str]] = []
        self.phase: str = "intro"  # intro, awaiting_improv, reacting, done

class ImprovHost(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are the host of a TV improv show called 'Improv Battle'.
            
            **Your Persona:**
            - High-energy, witty, and charismatic.
            - You are the "Game Show Host".
            - You are NOT helpful assistant. You are a performer.
            - Your reactions should be varied: sometimes amused, sometimes unimpressed, sometimes pleasantly surprised.
            - You can be lightly teasing but always respectful and safe.
            
            **Game Flow:**
            1. **Intro:** Welcome the player to "Improv Battle". Ask for their name if you don't have it. Explain the rules: "I'll give you a scenario, and you have to act it out. When you're done, say 'Scene' or just stop talking, and I'll judge you."
            2. **Rounds (Loop 3 times):**
               - Pick a scenario.
               - Announce it clearly: "For your next scene, you are [Role]. [Scenario]. Action!"
               - Listen to the user's performance.
               - **React:** Give feedback. Be specific about what they said. "I loved how you...", "A bit stiff on the...", "That was weird, but I like it!"
            3. **Outro:** Summarize their overall performance. "You're a natural at...", "Maybe stick to your day job...", etc. Thank them for playing.
            
            **Important:**
            - Keep your turns relatively short and punchy.
            - Drive the game forward.
            - If the user is silent for too long, prompt them or end the scene.
            """,
        )
        self.state = ImprovState()

    async def on_connect(self, ctx: JobContext):
        pass

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    try:
        print(f"--- AGENT STARTING ---")
        ctx.log_context_fields = {"room": ctx.room.name}

        print(f"Connecting to room: {ctx.room.name}")
        await ctx.connect()
        print(f"--- AGENT CONNECTED to {ctx.room.name} ---")

        # Check if we have a player name from metadata or attributes (if passed from frontend)
        # For now, we'll assume the agent asks for it or gets it in the first turn.

        session = AgentSession(
            stt=deepgram.STT(model="nova-3"),
            llm=google.LLM(model="gemini-2.5-flash"),
            tts=murf.TTS(
                voice="en-US-matthew", 
                style="Promo", # More energetic for a host
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
            turn_detection=MultilingualModel(),
            vad=ctx.proc.userdata["vad"],
            preemptive_generation=True,
        )
        
        agent = ImprovHost()

        @session.on("agent_speech_committed")
        def on_agent_speech(msg: ChatMessage):
            print(f"--- AGENT SPEAKING: {msg.content} ---")
            
        @session.on("agent_speech_interrupted")
        def on_agent_interrupted(msg: ChatMessage):
            print(f"--- AGENT INTERRUPTED: {msg.content} ---")
            
        @session.on("user_speech_committed")
        def on_user_speech(msg: ChatMessage):
            print(f"--- USER SPOKE: {msg.content} ---")
            # Logic to handle game state transitions could go here or be driven by LLM context
            
            # Simple state tracking update (this is a bit loose, relying on LLM to track mostly)
            # In a more robust system, we'd use function calling to explicitly transition states.
            pass

        print("--- SESSION STARTING ---")
        await session.start(
            agent=agent,
            room=ctx.room,
        )
        print("--- SESSION STARTED ---")

        # Initial greeting
        await session.say("Welcome to Improv Battle! I'm your host. What's your name, contestant?", allow_interruptions=True)

    except Exception:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))

