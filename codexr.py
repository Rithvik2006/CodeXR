import streamlit as st
import json
import os
import google.generativeai as genai
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment!")

genai.configure(api_key=GEMINI_KEY)

class Subtask(BaseModel):
    step: Optional[int] = None
    description: str

class CodeSnippet(BaseModel):
    language: str
    code: str

class Gotcha(BaseModel):
    title: str
    description: str

class BestPractice(BaseModel):
    title: str
    description: str

class DocLink(BaseModel):
    title: Optional[str] = None
    label: Optional[str] = None
    link: Optional[str] = None
    url: Optional[str] = None

    def display_label(self) -> str:
        return self.title or self.label or "Link"

    def display_url(self) -> str:
        return self.link or self.url or "#"

class CodeXRResponse(BaseModel):
    subtasks: List[Subtask]
    code_snippet: CodeSnippet
    gotchas: List[Gotcha]
    best_practices: List[BestPractice]
    difficulty_rating: str
    documentation_links: List[DocLink]

def build_rag_index():
    docs = []
    if os.path.exists("docs/unity_xr.txt"):
        with open("docs/unity_xr.txt", "r", encoding="utf-8") as f:
            docs.append(f.read())
    if os.path.exists("docs/unreal_vr.txt"):
        with open("docs/unreal_vr.txt", "r", encoding="utf-8") as f:
            docs.append(f.read())
    if os.path.exists("docs/shader_ref.txt"):
        with open("docs/shader_ref.txt", "r", encoding="utf-8") as f:
            docs.append(f.read())

    if not docs:
        return None

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_texts(docs, embeddings)

rag_index = build_rag_index()

def rag_search(query: str, k: int = 3):
    if rag_index:
        results = rag_index.similarity_search(query, k=k)
        return [r.page_content for r in results]
    return []

def web_search(query: str):
    try:
        search = GoogleSerperAPIWrapper(serper_api_key=os.getenv("SERPER_API_KEY"))
        results = search.results(query)
        snippets, docs = [], []
        for r in results.get("organic", [])[:5]:
            snippets.append(r.get("snippet", ""))
            docs.append({
                "title": r.get("title", "Link"),
                "link": r.get("link", "#")
            })
        return snippets, docs
    except Exception as e:
        return [f"Error fetching docs: {e}"], []

def classify_query(query: str) -> str:
    q = query.lower()
    if "unity" in q or "c#" in q:
        return "Unity"
    elif "unreal" in q or "c++" in q:
        return "Unreal"
    elif "shader" in q or "hlsl" in q or "glsl" in q:
        return "Shader"
    else:
        return "General"

def generate_response(query: str, category: str, debug_mode: bool = False) -> CodeXRResponse:
    if debug_mode:
        prompt = f"""
You are CodeXR Debugger.
The developer pasted this error log:

{query}

TASK:
- Explain what the error means.
- Suggest at least 1 probable fix.
- Provide ready-to-paste code if needed.
Respond STRICTLY in JSON with keys:
subtasks, code_snippet, gotchas, best_practices, difficulty_rating, documentation_links
"""
        context_text = ""
        docs = []
    else:
        rag_snippets = rag_search(query, k=3)
        if rag_snippets:
            context_text = "\n\n".join(rag_snippets)
            docs = []
        else:
            snippets, docs = web_search(query)
            context_text = "\n\n".join(snippets)

        prompt = f"""
You are CodeXR, an AI coding assistant for AR/VR developers.
The developer asked: "{query}"
Category: {category}

Here are relevant documentation snippets:
{context_text}

TASK:
- Provide step-by-step subtasks.
- Provide a FULL, ready-to-paste code snippet in the correct language.
- No placeholders in code.
- Provide gotchas and best practices.
- Assign difficulty (Easy/Medium/Hard).
- Include documentation links (use {docs} if available).

Respond STRICTLY in JSON with keys:
subtasks, code_snippet, gotchas, best_practices, difficulty_rating, documentation_links
"""

model = genai.GenerativeModel("gemini-1.5-pro")
response = model.generate_content(prompt)

try:
    parsed = json.loads(response.text)
    return CodeXRResponse.parse_obj(parsed)
except Exception as e:
    return CodeXRResponse(
        subtasks=[Subtask(description="Error parsing response")],
        code_snippet=CodeSnippet(language="python", code="// Could not parse response"),
        gotchas=[Gotcha(title="Parse Error", description=str(e))],
        best_practices=[],
        difficulty_rating="Unknown",
        documentation_links=[DocLink(**d) for d in docs]
        )

st.set_page_config(page_title="CodeXR - AI Coding Assistant", layout="wide")
st.title("🤖 CodeXR: AI Coding Assistant for AR/VR Developers")

debug_mode = st.checkbox("🐞 Debugging Mode")

query = st.text_area(
    "Enter your AR/VR coding query:" if not debug_mode else "Paste your error logs here:",
    placeholder="e.g. How do I add teleport locomotion in Unity VR?" if not debug_mode else "e.g. NullReferenceException: TeleportationProvider not set"
)

if st.button("Generate Solution"):
    if query.strip() == "":
        st.warning("Please enter a query.")
    else:
        category = classify_query(query)
        response = generate_response(query, category, debug_mode)

        st.subheader(f"Category: {category if not debug_mode else 'Debugging'}")

        st.markdown("### ✅ Subtasks")
        for step in response.subtasks:
            if step.step:
                st.write(f"- **Step {step.step}:** {step.description}")
            else:
                st.write(f"- {step.description}")

        st.markdown("### 💻 Code Snippet")
        st.code(response.code_snippet.code, language=response.code_snippet.language)

        st.markdown("### ⚠️ Gotchas")
        for g in response.gotchas:
            st.write(f"- **{g.title}:** {g.description}")

        st.markdown("### ✅ Best Practices")
        for bp in response.best_practices:
            st.write(f"- **{bp.title}:** {bp.description}")

        st.markdown("### 🎯 Difficulty Rating")
        st.info(response.difficulty_rating)

        st.markdown("### 📖 Documentation Links")
        for doc in response.documentation_links:
            st.markdown(f"- [{doc.display_label()}]({doc.display_url()})", unsafe_allow_html=True)

        st.markdown("### 🔧 Raw JSON Output")
        st.json(response.dict(exclude_none=True))
