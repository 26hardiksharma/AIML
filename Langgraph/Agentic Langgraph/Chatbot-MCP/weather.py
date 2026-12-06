from mcp.server.fastmcp import FastMCP
import os
from dotenv import load_dotenv
import httpx

import requests
load_dotenv()


mcp = FastMCP("Weather")


WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
@mcp.tool()
async def get_weather(location:str) -> dict:
    """
    Fetches the weather of a given city
    """
    url = "https://api.weatherapi.com/v1/current.json"
    
    params = {
        "key": WEATHER_API_KEY,
        "q":location
    }
    async with httpx.AsyncClient() as client:
        response = requests.get(url,params=params)

    data = response.json()

    weather = data["current"]["condition"]["text"]
    temp = data["current"]["temp_c"]

    return {
        "location": data["location"]["name"],
        "temperature_c": data["current"]["temp_c"],
        "condition": data["current"]["condition"]["text"]
    }
