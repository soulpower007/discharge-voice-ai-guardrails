import logging

from dotenv import load_dotenv
from livekit.agents import (
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
    room_io,
)
from livekit.plugins import ai_coustics, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from discharge.agents.coordinator import DischargeCoordinatorAgent
from discharge.models.call_state import CallState, call_state_from_metadata
from discharge.observers import start_safety_observer

logger = logging.getLogger("agent")

load_dotenv(".env.local")


def build_call_state(ctx: JobContext) -> CallState:
    """Build session state from job and room metadata, with dev defaults.

    Patient context injection pattern: job dispatch metadata or room metadata,
    with dev defaults for console testing. See BUILD_PLAN §6.
    """
    state = call_state_from_metadata(ctx.job.metadata)

    if ctx.room.metadata:
        state = call_state_from_metadata(ctx.room.metadata, patient_id=state.patient_id)

    return state


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: JobContext):
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    call_state = build_call_state(ctx)

    # Typed userdata: https://docs.livekit.io/agents/logic/agents-handoffs/
    session = AgentSession[CallState](
        llm=inference.LLM(model="openai/gpt-4.1-mini"),
        stt=inference.STT(model="deepgram/nova-3", language="multi"),
        tts=inference.TTS(
            model="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
        userdata=call_state,
    )

    start_safety_observer(session, inference.LLM(model="openai/gpt-4.1"))

    await session.start(
        agent=DischargeCoordinatorAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)
