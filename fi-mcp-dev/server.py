import os
import uuid
import json
from fastmcp import FastMCP
from tinydb import TinyDB, Query

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DATA_DIR = os.path.join(BASE_DIR, "test_data_dir")

mcp = FastMCP("Persistent MCP Server")

# -------------------------
# TinyDB setup for sessions
# -------------------------
DB_FILE = os.path.join(BASE_DIR, "db.json")
db = TinyDB(DB_FILE)
users_table = db.table("users")

# -------------------------
# MCP Tools
# -------------------------

@mcp.tool
def login(phone: str):
    """
    Logs in a user by phone.
    Returns existing session_id if user already logged in.
    """
    User = Query()
    user = users_table.get(User.phone == phone)
    
    if user:
        return {"session_id": user["session_id"]}
    
    # Generate new session
    session_id = str(uuid.uuid4())
    users_table.upsert({
        "phone": phone,
        "session_id": session_id,
    }, User.phone == phone)

    # Ensure user directory exists
    user_dir = os.path.join(TEST_DATA_DIR, phone)
    os.makedirs(user_dir, exist_ok=True)

    return {"session_id": session_id}

@mcp.tool
def call_tool(session_id: str, name: str):
    print(f"call_tool called with session_id={session_id}, name={name}")
    """
    Calls a user tool by name using the session_id.
    Validates session and reads JSON tool data from user's folder.
    """
    User = Query()
    user = users_table.get(User.session_id == session_id)
    if not user:
        raise ValueError("Invalid session_id. Please login again.")

    user_dir = os.path.join(TEST_DATA_DIR, user["phone"])
    tool_file = os.path.join(user_dir, f"{name}.json")
    if not os.path.exists(tool_file):
        raise FileNotFoundError(f"Tool '{name}' not found for user {user['phone']}")

    with open(tool_file, "r") as f:
        data = json.load(f)
    return data

@mcp.tool
def list_tools(session_id: str):
    """
    Returns a list of tools available for the logged-in user.
    """
    User = Query()
    user = users_table.get(User.session_id == session_id)
    if not user:
        raise ValueError("Invalid session_id. Please login again.")

    user_dir = os.path.join(TEST_DATA_DIR, user["phone"])
    if not os.path.exists(user_dir):
        return []

    tools = [f.replace(".json", "") for f in os.listdir(user_dir) if f.endswith(".json")]
    return tools

@mcp.tool
def logout(phone: str):
    """
    Logs out a user and removes the session.
    """
    User = Query()
    users_table.remove(User.phone == phone)
    return {"status": "logged out"}


# -------------------------
# Run MCP Server
# -------------------------
if __name__ == "__main__":
    print("Starting MCP server on http://127.0.0.1:8000/mcp")
    mcp.run(transport="http")
