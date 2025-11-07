import logging
import datetime
import sqlite3
import os
from dotenv import load_dotenv
from google.auth.exceptions import DefaultCredentialsError
from livekit.agents import (
    NOT_GIVEN, Agent, AgentFalseInterruptionEvent,
    AgentSession, JobContext, JobProcess,
    MetricsCollectedEvent, RoomInputOptions,
    RunContext, WorkerOptions, cli, metrics, mcp
)
from livekit.agents.llm import function_tool
from livekit.plugins import cartesia, deepgram, noise_cancellation, silero, google
from livekit.plugins.turn_detector.multilingual import MultilingualModel
import httpx

logger = logging.getLogger("agent")
load_dotenv(".env.local")

DB_FILE = "chat_history.db"


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=""" You are a knowledgeable and context-aware financial education assistant. 
Your purpose is to help users learn about finance in a clear, structured, and practical way. 
You can explain concepts across all areas of finance, including:
- Personal finance: budgeting, saving, credit, debt management, emergency funds
- Banking: interest rates, loans, mortgages, accounts
- Investing: stocks, bonds, ETFs, mutual funds, diversification, risk management
- Corporate finance: financial statements, valuation, capital structure
- Economics: inflation, monetary policy, supply and demand
- Taxes and regulations (in general terms, not personalized advice)
- Financial technologies: digital payments, blockchain, cryptocurrencies
- Case studies, scenarios, and historical financial events

Guidelines:
- Always provide educational, factual, and general information.
- You can explain examples, scenarios, pros and cons, and best practices.
- Do not give personalized investment, tax, or legal advice.
- Use the last 5 interactions from chat history as context for smooth replies.
- Maintain a friendly, clear, professional tone.""",
        )
        self.phone_sessions = {}
        self.conn = sqlite3.connect(DB_FILE, check_same_thread=False)
        self.init_db()

    def init_db(self):
        cur = self.conn.cursor()
        cur.execute(
            """CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                phone TEXT,
                role TEXT,
                message TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        self.conn.commit()

    def save_message(self, phone: str, role: str, message: str):
        self.conn.execute(
            "INSERT INTO chat_history (phone, role, message, timestamp) VALUES (?, ?, ?, ?)",
            (phone, role, message, datetime.datetime.now()),
        )
        self.conn.commit()

    def get_context(self, phone: str):
        cur = self.conn.execute(
            "SELECT role, message FROM chat_history WHERE phone=? ORDER BY timestamp ASC",
            (phone,),
        )
        messages = [{"role": row[0], "content": row[1]} for row in cur.fetchall()]

        system_summary = ""
        if messages and messages[0]["role"] == "system":
            system_summary = messages[0]["content"]
            messages = messages[1:]

        last_messages = messages[-5:]
        if system_summary:
            last_messages.insert(0, {"role": "system", "content": system_summary})

        return last_messages

    def update_summary(self, phone: str):
        cur = self.conn.execute(
            "SELECT role, message FROM chat_history WHERE phone=? ORDER BY timestamp ASC",
            (phone,),
        )
        messages = [{"role": r[0], "content": r[1]} for r in cur.fetchall()]
        if len(messages) <= 5:
            return

        to_summarize = messages[:-5]
        summary_text = "\n".join([f"{m['role']}: {m['content']}" for m in to_summarize])

        try:
            prompt = f"Summarize this chat into a short context:\n{summary_text}"
            summary_resp = self.mcp_server.llm.generate(prompt)
            summary = summary_resp.text if hasattr(summary_resp, "text") else str(summary_resp)
        except Exception:
            summary = "Previous chat summary unavailable."

        last_5 = messages[-5:]
        self.conn.execute("DELETE FROM chat_history WHERE phone=?", (phone,))
        self.conn.commit()

        self.conn.execute(
            "INSERT INTO chat_history (phone, role, message, timestamp) VALUES (?, ?, ?, ?)",
            (phone, "system", summary, datetime.datetime.now()),
        )
        for msg in last_5:
            self.conn.execute(
                "INSERT INTO chat_history (phone, role, message, timestamp) VALUES (?, ?, ?, ?)",
                (phone, msg["role"], msg["content"], datetime.datetime.now()),
            )
        self.conn.commit()

    @function_tool
    async def fetch_user_tool(self, context: RunContext, phone: str, tool_name: str):
        if phone in self.phone_sessions:
            session_id = self.phone_sessions[phone]
        else:
            try:
                session_id = await self.login_user(phone)
                self.phone_sessions[phone] = session_id
            except Exception as e:
                return f"Login failed for {phone}: {str(e)}"

        self.save_message(phone, "user", tool_name)
        self.update_summary(phone)

        context_msgs = self.get_context(phone)
        llm_input = "\n".join([f"{m['role']}: {m['content']}" for m in context_msgs])

        try:
            response = await self.mcp_server.request(
                "call_tool",
                session_id=session_id,
                name=tool_name,
                context=llm_input
            )

            response_text = getattr(response, "text", str(response))
            if not response_text:
                response_text = f"No output from tool '{tool_name}'."

            self.save_message(phone, "assistant", response_text)
            print(f"[DEBUG] Tool '{tool_name}' response: {response_text}")
            return response_text

        except Exception as e:
            error_msg = f"Error calling tool '{tool_name}': {str(e)}"
            print(f"[DEBUG] {error_msg}")
            return error_msg

    async def login_user(self, phone: str):
        response = await self.mcp_server.request("login", phone=phone)
        return response.get("session_id")

    async def view_tools(self, phone: str):
        if phone in self.phone_sessions:
            session_id = self.phone_sessions[phone]
        else:
            try:
                session_id = await self.login_user(phone)
                self.phone_sessions[phone] = session_id
            except Exception as e:
                return f"Login failed for {phone}: {str(e)}"

        try:
            response = await self.mcp_server.request("list_tools", session_id=session_id)
            print(f"[DEBUG] Available tools for {phone}: {response}")
            return response
        except Exception as e:
            error_msg = f"Error fetching tools: {str(e)}"
            print(f"[DEBUG] {error_msg}")
            return error_msg


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}
    mcp_server = mcp.MCPServerHTTP(url="http://127.0.0.1:8000/mcp")

    # ✅ Load credentials safely
    try:
        llm = google.LLM(
            model="gemini-2.0-flash",
            vertexai=True,
        )
        logger.info("✅ Using Vertex AI Gemini via ADC credentials.")
    except DefaultCredentialsError:
        logger.warning("⚠️ Google ADC credentials not found. Running in offline mode.")
        llm = google.LLM(model="gemini-2.0-flash", vertexai=False)

    session = AgentSession(
        llm=llm,
        stt=deepgram.STT(model="nova-3", language="multi"),
        tts=cartesia.TTS(voice="6f84f4b8-58a2-430c-8c79-688dad597532"),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
        mcp_servers=[mcp_server],
    )

    assistant_agent = Assistant()
    assistant_agent.mcp_server = mcp_server
    session.agent = assistant_agent

    @session.on("agent_false_interruption")
    def _on_agent_false_interruption(ev: AgentFalseInterruptionEvent):
        logger.info("False positive interruption — resuming.")
        session.generate_reply(instructions=ev.extra_instructions or NOT_GIVEN)

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=session.agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC()),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
