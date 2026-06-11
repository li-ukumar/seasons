"""
Standalone Gemini smoke test for SeasonShift.

Uses the Google Gen AI SDK with Vertex AI authentication via ADC.
"""

import os
import traceback

from dotenv import load_dotenv


load_dotenv()

VERTEX_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
VERTEX_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")


def main() -> int:
    print(f"project={VERTEX_PROJECT or '(not set)'}")
    print(f"location={VERTEX_LOCATION}")

    try:
        from google import genai

        client = genai.Client(
            vertexai=True,
            project=VERTEX_PROJECT,
            location=VERTEX_LOCATION,
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents="Reply with exactly: gemini-ok",
        )
        print(response.text)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
