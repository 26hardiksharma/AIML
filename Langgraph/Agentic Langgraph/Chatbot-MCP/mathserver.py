from mcp.server.fastmcp import FastMCP
mcp = FastMCP("Math")

@mcp.tool()
def add(a:int,b:int):
    """
    Adds Two numbers
    """

    return a+b

@mcp.tool()
def multiply(a:int,b:int):
    """
    Multiplies two numbers
    """

    return a*b

@mcp.tool()
def divide(a:int,b:int):
    """Divides two numbers"""
    if(b == 0):
        return "Cannot divide by 0."
    return a/b

@mcp.tool()
def subtract(a:int,b:int):
    """Subtract two numbers."""
    return a-b

