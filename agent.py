import os
from groq import Groq

class WasteManagementAgent:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if self.api_key:
            self.client = Groq(api_key=self.api_key)
        else:
            self.client = None

    def analyze_fleet_status(self, bin_data: list, route_summary: dict) -> str:
        if not self.client:
            return "⚠️ **Groq API Key Missing.** Please set `GROQ_API_KEY` in Streamlit Secrets or sidebar."
        
        prompt = f"""
        You are an AI Operational Dispatcher for a Smart City Waste System.
        Analyze this telemetry and collection route, then generate a concise executive advisory report:
        
        Bin Telemetry: {bin_data}
        Calculated Route: {route_summary}
        
        Your response must include:
        1. 🚨 Critical Safety/Hazard Warnings (if hazardous bins exist)
        2. 🚛 Fleet & Route Optimization Recommendations
        3. 📋 Action Items for Field Drivers
        """
        
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a professional AI environmental logistics officer."},
                    {"role": "user", "content": prompt}
                ],
                model="llama-3.3-70b-versatile",
                temperature=0.3,
                max_tokens=600
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"❌ Error contacting Groq API: {str(e)}"
