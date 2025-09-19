import asyncio
import json
import sqlite3
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod

# LangChain imports
from langchain.tools import BaseTool, tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


# MCP Protocol Base Classes
class MCPResource:
    """Represents a resource that can be accessed via MCP"""
    def __init__(self, name: str, description: str, resource_type: str):
        self.name = name
        self.description = description
        self.resource_type = resource_type
        self.created_at = datetime.now()


class MCPServer(ABC):
    """Base class for MCP servers"""
    def __init__(self, name: str):
        self.name = name
        self.resources: Dict[str, MCPResource] = {}
        self.capabilities: List[str] = []
    
    @abstractmethod
    async def initialize(self):
        """Initialize the MCP server"""
        pass
    
    @abstractmethod
    async def handle_request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle MCP requests"""
        pass
    
    def register_resource(self, resource: MCPResource):
        """Register a resource with the server"""
        self.resources[resource.name] = resource
    
    def get_capabilities(self) -> List[str]:
        """Return server capabilities"""
        return self.capabilities


# Database MCP Server Implementation
class DatabaseMCPServer(MCPServer):
    """MCP Server for database operations"""
    
    def __init__(self, db_path: str = "mcp_data.db"):
        super().__init__("database_server")
        self.db_path = db_path
        self.connection = None
        self.capabilities = ["query", "schema", "insert", "update"]
    
    async def initialize(self):
        """Initialize database connection and create tables"""
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row  # Enable dict-like access
        
        # Create sample tables
        cursor = self.connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY,
                user_id INTEGER,
                title TEXT NOT NULL,
                description TEXT,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        # Insert sample data if tables are empty
        cursor.execute("SELECT COUNT(*) FROM users")
        if cursor.fetchone()[0] == 0:
            sample_users = [
                ("Alice Johnson", "alice@example.com"),
                ("Bob Smith", "bob@example.com"),
                ("Carol Davis", "carol@example.com")
            ]
            cursor.executemany("INSERT INTO users (name, email) VALUES (?, ?)", sample_users)
            
            sample_tasks = [
                (1, "Complete project proposal", "Write and submit the Q4 project proposal", "pending"),
                (1, "Review code", "Review the new feature implementation", "completed"),
                (2, "Client meeting", "Meet with the new client to discuss requirements", "in_progress"),
                (3, "Update documentation", "Update the API documentation", "pending")
            ]
            cursor.executemany(
                "INSERT INTO tasks (user_id, title, description, status) VALUES (?, ?, ?, ?)", 
                sample_tasks
            )
        
        self.connection.commit()
        
        # Register resources
        self.register_resource(MCPResource("users", "User management table", "table"))
        self.register_resource(MCPResource("tasks", "Task management table", "table"))
    
    async def handle_request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle database MCP requests"""
        try:
            if method == "query":
                return await self._execute_query(params.get("sql", ""), params.get("params", []))
            elif method == "schema":
                return await self._get_schema(params.get("table"))
            elif method == "insert":
                return await self._insert_data(params.get("table"), params.get("data", {}))
            else:
                return {"error": f"Unknown method: {method}"}
        except Exception as e:
            return {"error": str(e)}
    
    async def _execute_query(self, sql: str, params: List = None) -> Dict[str, Any]:
        """Execute a SQL query safely"""
        if params is None:
            params = []
        
        # Basic SQL injection prevention
        forbidden_keywords = ["DROP", "DELETE", "TRUNCATE", "ALTER"]
        if any(keyword in sql.upper() for keyword in forbidden_keywords):
            return {"error": "Query contains forbidden operations"}
        
        cursor = self.connection.cursor()
        cursor.execute(sql, params)
        
        if sql.strip().upper().startswith("SELECT"):
            results = [dict(row) for row in cursor.fetchall()]
            return {"success": True, "data": results, "row_count": len(results)}
        else:
            self.connection.commit()
            return {"success": True, "affected_rows": cursor.rowcount}
    
    async def _get_schema(self, table_name: str = None) -> Dict[str, Any]:
        """Get database schema information"""
        cursor = self.connection.cursor()
        
        if table_name:
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns = cursor.fetchall()
            return {
                "table": table_name,
                "columns": [dict(col) for col in columns]
            }
        else:
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]
            return {"tables": tables}
    
    async def _insert_data(self, table: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert data into a table"""
        columns = ", ".join(data.keys())
        placeholders = ", ".join(["?" for _ in data.keys()])
        sql = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        
        cursor = self.connection.cursor()
        cursor.execute(sql, list(data.values()))
        self.connection.commit()
        
        return {"success": True, "inserted_id": cursor.lastrowid}


# File System MCP Server
class FileSystemMCPServer(MCPServer):
    """MCP Server for file system operations"""
    
    def __init__(self, base_path: str = "./mcp_files"):
        super().__init__("filesystem_server")
        self.base_path = base_path
        self.capabilities = ["read", "write", "list", "exists"]
    
    async def initialize(self):
        """Initialize file system server"""
        os.makedirs(self.base_path, exist_ok=True)
        
        # Create sample files
        sample_files = {
            "notes.txt": "This is a sample note file.\nIt contains multiple lines of text.",
            "config.json": json.dumps({"app_name": "MCP Agent", "version": "1.0", "debug": True}, indent=2),
            "README.md": "# MCP Agent\n\nThis is a sample project using MCP with LangChain."
        }
        
        for filename, content in sample_files.items():
            filepath = os.path.join(self.base_path, filename)
            if not os.path.exists(filepath):
                with open(filepath, 'w') as f:
                    f.write(content)
        
        self.register_resource(MCPResource("files", "File system access", "filesystem"))
    
    async def handle_request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle file system MCP requests"""
        try:
            if method == "read":
                return await self._read_file(params.get("path", ""))
            elif method == "write":
                return await self._write_file(params.get("path", ""), params.get("content", ""))
            elif method == "list":
                return await self._list_directory(params.get("path", ""))
            elif method == "exists":
                return await self._file_exists(params.get("path", ""))
            else:
                return {"error": f"Unknown method: {method}"}
        except Exception as e:
            return {"error": str(e)}
    
    async def _read_file(self, path: str) -> Dict[str, Any]:
        """Read file contents"""
        full_path = os.path.join(self.base_path, path)
        
        if not os.path.exists(full_path):
            return {"error": "File not found"}
        
        if not os.path.isfile(full_path):
            return {"error": "Path is not a file"}
        
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return {"success": True, "content": content, "path": path}
    
    async def _write_file(self, path: str, content: str) -> Dict[str, Any]:
        """Write content to file"""
        full_path = os.path.join(self.base_path, path)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return {"success": True, "path": path, "bytes_written": len(content.encode('utf-8'))}
    
    async def _list_directory(self, path: str = "") -> Dict[str, Any]:
        """List directory contents"""
        full_path = os.path.join(self.base_path, path)
        
        if not os.path.exists(full_path):
            return {"error": "Directory not found"}
        
        if not os.path.isdir(full_path):
            return {"error": "Path is not a directory"}
        
        items = []
        for item in os.listdir(full_path):
            item_path = os.path.join(full_path, item)
            items.append({
                "name": item,
                "type": "directory" if os.path.isdir(item_path) else "file",
                "size": os.path.getsize(item_path) if os.path.isfile(item_path) else None
            })
        
        return {"success": True, "items": items, "path": path}
    
    async def _file_exists(self, path: str) -> Dict[str, Any]:
        """Check if file exists"""
        full_path = os.path.join(self.base_path, path)
        exists = os.path.exists(full_path)
        
        return {
            "success": True, 
            "exists": exists,
            "path": path,
            "type": "directory" if exists and os.path.isdir(full_path) else "file" if exists else None
        }


# MCP Client that connects to servers
class MCPClient:
    """Client for connecting to MCP servers"""
    
    def __init__(self):
        self.servers: Dict[str, MCPServer] = {}
    
    def register_server(self, server: MCPServer):
        """Register an MCP server"""
        self.servers[server.name] = server
    
    async def initialize_servers(self):
        """Initialize all registered servers"""
        for server in self.servers.values():
            await server.initialize()
    
    async def call_server(self, server_name: str, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Call a method on a specific server"""
        if server_name not in self.servers:
            return {"error": f"Server {server_name} not found"}
        
        server = self.servers[server_name]
        return await server.handle_request(method, params)


# LangChain Tools that use MCP
class DatabaseQueryInput(BaseModel):
    sql: str = Field(description="SQL query to execute")
    params: List[str] = Field(default=[], description="Query parameters")

class DatabaseQueryTool(BaseTool):
    name = "database_query"
    description = "Execute SQL queries on the database. Use SELECT statements to retrieve data."
    args_schema = DatabaseQueryInput
    
    def __init__(self, mcp_client: MCPClient):
        super().__init__()
        self.mcp_client = mcp_client
    
    def _run(self, sql: str, params: List[str] = None) -> str:
        if params is None:
            params = []
        
        # Run async function in sync context
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                self.mcp_client.call_server("database_server", "query", {"sql": sql, "params": params})
            )
        finally:
            loop.close()
        
        if "error" in result:
            return f"Error: {result['error']}"
        
        return json.dumps(result, indent=2)


class FileReadInput(BaseModel):
    path: str = Field(description="Path to the file to read")

class FileReadTool(BaseTool):
    name = "file_read"
    description = "Read the contents of a file"
    args_schema = FileReadInput
    
    def __init__(self, mcp_client: MCPClient):
        super().__init__()
        self.mcp_client = mcp_client
    
    def _run(self, path: str) -> str:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                self.mcp_client.call_server("filesystem_server", "read", {"path": path})
            )
        finally:
            loop.close()
        
        if "error" in result:
            return f"Error: {result['error']}"
        
        return result.get("content", "")


class FileListInput(BaseModel):
    path: str = Field(default="", description="Directory path to list (empty for root)")

class FileListTool(BaseTool):
    name = "file_list"
    description = "List files and directories in a given path"
    args_schema = FileListInput
    
    def __init__(self, mcp_client: MCPClient):
        super().__init__()
        self.mcp_client = mcp_client
    
    def _run(self, path: str = "") -> str:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                self.mcp_client.call_server("filesystem_server", "list", {"path": path})
            )
        finally:
            loop.close()
        
        if "error" in result:
            return f"Error: {result['error']}"
        
        return json.dumps(result.get("items", []), indent=2)


# Main MCP AI Agent
class MCPAIAgent:
    """AI Agent with MCP capabilities"""
    
    def __init__(self, openai_api_key: str):
        self.mcp_client = MCPClient()
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=openai_api_key
        )
        self.tools = []
        self.agent = None
        self.agent_executor = None
    
    async def initialize(self):
        """Initialize the MCP agent"""
        # Create and register MCP servers
        db_server = DatabaseMCPServer()
        fs_server = FileSystemMCPServer()
        
        self.mcp_client.register_server(db_server)
        self.mcp_client.register_server(fs_server)
        
        # Initialize all servers
        await self.mcp_client.initialize_servers()
        
        # Create LangChain tools
        self.tools = [
            DatabaseQueryTool(self.mcp_client),
            FileReadTool(self.mcp_client),
            FileListTool(self.mcp_client)
        ]
        
        # Create agent prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI agent with access to database and file system resources via MCP (Model Context Protocol).

Available tools:
- database_query: Execute SQL queries on the database (users and tasks tables available)
- file_read: Read file contents
- file_list: List files and directories

You can help users with:
- Querying user and task data
- Reading and analyzing files
- Exploring the file system
- Data analysis and reporting

Always be helpful and provide clear explanations of what you're doing."""),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}")
        ])
        
        # Create agent
        self.agent = create_openai_tools_agent(self.llm, self.tools, prompt)
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True
        )
    
    async def run(self, query: str) -> str:
        """Run a query through the agent"""
        if not self.agent_executor:
            await self.initialize()
        
        try:
            result = await self.agent_executor.ainvoke({"input": query})
            return result["output"]
        except Exception as e:
            return f"Error executing query: {str(e)}"


# Example usage
async def main():
    # Note: Replace with your actual OpenAI API key
    OPENAI_API_KEY = "your-openai-api-key-here"
    
    if OPENAI_API_KEY == "your-openai-api-key-here":
        print("Please set your OpenAI API key in the OPENAI_API_KEY variable")
        return
    
    # Create and initialize the MCP AI agent
    agent = MCPAIAgent(OPENAI_API_KEY)
    await agent.initialize()
    
    # Example queries
    queries = [
        "What users are in the database?",
        "Show me all pending tasks",
        "What files are available in the file system?",
        "Read the content of notes.txt file",
        "Find all tasks for user Alice Johnson",
        "What's in the config.json file?"
    ]
    
    print("=== MCP AI Agent Demo ===\n")
    
    for query in queries:
        print(f"Query: {query}")
        print("-" * 50)
        
        response = await agent.run(query)
        print(f"Response: {response}\n")
        print("=" * 70)


if __name__ == "__main__":
    # Run the example
    print("MCP AI Agent with LangChain")
    print("This example requires an OpenAI API key to run.")
    print("Please set the OPENAI_API_KEY variable in the main() function.")
    
    # Uncomment the following line to run the example (after setting your API key)
    # asyncio.run(main())