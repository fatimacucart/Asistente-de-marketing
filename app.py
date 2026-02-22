from __future__ import annotations

import re
import uuid
from collections import Counter
from typing import TypedDict, List, Dict, Any, Optional, Literal

import streamlit as st

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient


# -------------------------
# Estado del grafo (esto es lo que pasa por todo el grafo y se va actualizanod en cada nodo)
# -------------------------
class State(TypedDict, total=False):
    product: str #esto lo introduce el usuario
    audience: str
    goal: str

    hooks: List[str] #lista de titulares que te da gemini
    web_snippets: List[str] #textos cortos que devuleve tavily
    keywords: List[str] #palabras frecuentes extraídas de los textos de tavily
    scored_hooks: List[Dict[str, Any]] #titulares con su respectiva puntuación

    chosen_hook: str #aquí es donde se introduce human-in-the-loop
    final_copies: List[str]
    
    approved_copies: bool
    regen_count: int


# -------------------------
# Helpers
# -------------------------
def extract_keywords_from_snippets(snippets: List[str], top_k: int = 8) -> List[str]:
    # extrae las keywords de los titulares de tavily (se le pasa como parámetro)
    text = " ".join(snippets).lower()
    words = re.findall(r"[a-záéíóúñü]{4,}", text) #al menos palabras de 4 letras

    stop = {
        "para", "como", "este", "esta", "pero", "porque", "tiene", "todo", "más", "menos",
        "muy", "sobre", "entre", "cuando", "donde", "desde", "hasta", "estos", "estas",
        "también", "cada", "puede", "será", "hacer", "cómo", "aquí", "allí", "solo", "sólo",
        "mejor", "peor", "gran", "buena", "buenas", "bueno", "buenos"
    } #quita palabras comunes
    words = [w for w in words if w not in stop]
    return [w for w, _ in Counter(words).most_common(top_k)]


def build_graph(llm: ChatGoogleGenerativeAI, tavily: TavilyClient):
    """
    Grafo:
      hooks -> tool -> keywords -> score -> HITL(interrupt) -> final -> END
    """

    def generate_hooks(state: State) -> State: #aquí es donde el llm genera los titulares
        prompt = [
            SystemMessage(content=(
                "Eres un copywriter de performance. Genera 5 titulares cortos (máx 8 palabras), "
                "variados (dolor, aspiracional, prueba social, urgencia, beneficio). "
                "Devuelve SOLO líneas separadas, sin numeración."
            )),
            HumanMessage(content=( #esto es lo que el usuario ha definido
                f"Producto: {state['product']}\n"
                f"Público: {state['audience']}\n"
                f"Objetivo: {state['goal']}"
            )),
        ]
        #llama al llm y limpia el texto de espacios, saltos de línea...
        text = (llm.invoke(prompt).content or "").strip()
        #convierte el texto en una lista
        hooks = [h.strip("•- ").strip() for h in text.split("\n") if h.strip()]
        hooks = hooks[:5] #devuelve solo las 5 primeras
        if len(hooks) < 5:
            # fallback por si el modelo devuelve menos
            while len(hooks) < 5:
                hooks.append(f"{state['product']} para {state['audience']}")
            hooks = hooks[:5]
        return {**state, "hooks": hooks} #devuelve los hooks y el estado actualizado


    def tavily_tool_node(state: State) -> State: #aquí se crea la tool de tavilt
        q = f"{state['product']} anuncio slogan {state['audience']} {state['goal']}"
        res = tavily.search(query=q, max_results=5, include_raw_content=False)
        snippets: List[str] = []
        #extrae solo el texto útil (toma solo el campo content)
        for r in res.get("results", []):
            c = (r.get("content") or "").strip()
            if c:
                snippets.append(c)
        return {**state, "web_snippets": snippets}


    def keywords_node(state: State) -> State: #toma los textos que devuelve tavily y extrae las keywords y las guarda en el estado
        kws = extract_keywords_from_snippets(state.get("web_snippets", []), top_k=8)
        return {**state, "keywords": kws}

    def score_node(state: State) -> State: #cuenta cuántas keywords aparecen en cada titular y les asigna una puntuación
        kws = state.get("keywords", []) 
        scored: List[Dict[str, Any]] = []
        for h in state.get("hooks", []):
            h_low = h.lower()
            score = sum(1 for k in kws if k in h_low)
            scored.append({"hook": h, "score": score})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return {**state, "scored_hooks": scored}

    def hitl_choose_hook(state: State) -> State:
        # Aquí está el HITL REAL: el grafo se detiene y espera al humano.
        # interrupt() devuelve el valor con el que reanudes (Command(resume=...)).
        chosen_hook: str = interrupt({
            "type": "choose_hook",
            "keywords_seen": state.get("keywords", []),
            "hooks_ranked": state.get("scored_hooks", []),
            "instruction": "Elige (o edita) el titular ganador y reanuda con ese texto."
        })
        return {**state, "chosen_hook": chosen_hook}
    
    from typing import Literal

    def review_copies_node(state: State) -> State:
        """
        HITL: el usuario aprueba las copies o pide regenerarlas.
        interrupt() devolverá un dict como: {"action": "approve"} o {"action":"regenerate"}
        """
        decision = interrupt({
            "type": "review_copies",
            "copies": state.get("final_copies", []),
            "instruction": "Aprueba o regenera. Devuelve {'action':'approve'} o {'action':'regenerate'}"
        })

        action = (decision or {}).get("action", "approve")
        approved = (action == "approve")

        # contador opcional
        regen_count = int(state.get("regen_count", 0))
        if action == "regenerate":
            regen_count += 1

        return {**state, "approved_copies": approved, "regen_count": regen_count} 
    
    def route_after_review(state: State) -> Literal["final", "__end__"]:
        # Si aprueba -> END. Si no -> volver a generar copies.
        return "__end__" if state.get("approved_copies") else "final"

    def final_copies_node(state: State) -> State:
        prompt = [
            SystemMessage(content=(
                "Eres un copywriter de performance. Escribe 3 copies de anuncio (1-2 líneas). "
                "Cada copy debe apoyar el titular y terminar con un CTA corto. "
                "Devuelve SOLO 3 líneas, sin numeración."
            )),
            HumanMessage(content=(
                f"Titular elegido: {state['chosen_hook']}\n"
                f"Producto: {state['product']}\n"
                f"Público: {state['audience']}\n"
                f"Objetivo: {state['goal']}"
            )),
        ]
        text = (llm.invoke(prompt).content or "").strip()
        copies = [c.strip("•- ").strip() for c in text.split("\n") if c.strip()]
        copies = copies[:3]
        if len(copies) < 3:
            while len(copies) < 3:
                copies.append("Empieza hoy. Pruébalo ahora.")
        return {**state, "final_copies": copies}

    #aquí crea todos los nodos
    g = StateGraph(State)
    g.add_node("hooks", generate_hooks)
    g.add_node("tool", tavily_tool_node)
    g.add_node("keywords", keywords_node)
    g.add_node("score", score_node)
    g.add_node("hitl", hitl_choose_hook)
    g.add_node("final", final_copies_node)
    g.add_node("review_copies", review_copies_node)

    #aquí crea las aristas
    g.set_entry_point("hooks")
    g.add_edge("hooks", "tool")
    g.add_edge("tool", "keywords")
    g.add_edge("keywords", "score")
    g.add_edge("score", "hitl")
    g.add_edge("hitl", "final")
    g.add_edge("final", "review_copies")
    g.add_conditional_edges(
        "review_copies",
        route_after_review,
        {
            "final": "final",
            "__end__": END,
        },
    )

    # Checkpointer en memoria (suficiente para demo Streamlit)
    checkpointer = MemorySaver()
    app = g.compile(checkpointer=checkpointer)
    return app


# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Marketing Assistant", layout="centered")

st.title("🚀 Marketing Assistant")

st.markdown("""
Esta aplicación genera titulares de anuncio usando Gemini, analiza el lenguaje del mercado 
mediante una búsqueda web (Tavily) y te permite elegir el mejor titular antes de generar 
3 copies finales listos para usar.
""")

with st.sidebar:
    st.header("🔑 API keys (se piden antes de iniciar)")
    gemini_key = st.text_input("GEMINI_API_KEY", type="password")
    tavily_key = st.text_input("TAVILY_API_KEY", type="password")

if not gemini_key or not tavily_key:
    st.info("Introduce ambas keys para habilitar la app.")
    st.stop()


# Session state init
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread-{uuid.uuid4()}"
if "graph" not in st.session_state:
    st.session_state.graph = None
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None


# Build LLM + Tool + Graph (solo cuando hay keys)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.5,
    google_api_key=gemini_key,
)
tavily = TavilyClient(api_key=tavily_key)

if st.session_state.graph is None:
    st.session_state.graph = build_graph(llm, tavily)


config = {"configurable": {"thread_id": st.session_state.thread_id}}


st.subheader("🎯 Datos de campaña")
product = st.text_input("Producto", placeholder="Ej: Curso de finanzas personales")
audience = st.text_input("Público", placeholder="Ej: Jóvenes profesionales")
goal = st.text_input("Objetivo", placeholder="Ej: Suscripciones")

col1, col2 = st.columns(2)
with col1:
    start = st.button("▶️ Empezar")
with col2:
    reset = st.button("🔄 Reiniciar")

if reset:
    st.session_state.thread_id = f"thread-{uuid.uuid4()}"
    st.session_state.pending_interrupt = None
    st.session_state.last_result = None
    # reconstruimos grafo para limpiar memoria del checkpointer
    st.session_state.graph = build_graph(llm, tavily)
    st.rerun()


graph = st.session_state.graph

# -------------------------
# Mostrar diagrama del grafo
# -------------------------
st.subheader("🗺️ Flujo del sistema")

st.markdown("""
A continuación se muestra el flujo interno del sistema.  
Cada vez que pulses **▶️ Empezar**, la app recorre estos pasos:

1. **Generar titulares (Gemini):** crea 5 titulares cortos basados en tu producto, público y objetivo.
2. **Búsqueda web (Tavily):** busca resultados relacionados para obtener señales del lenguaje del mercado.
3. **Extraer keywords:** detecta palabras frecuentes a partir de los snippets devueltos por Tavily.
4. **Puntuar titulares:** asigna una puntuación a cada titular según cuántas keywords contiene.
5. **Human-in-the-loop (titular):** tú eliges (o editas) el titular ganador.
6. **Generar copies finales (Gemini):** crea 3 textos cortos de anuncio basados en el titular elegido.
7. **Human-in-the-loop (copies):** apruebas las copies o pides regenerarlas (bucle).
8. **Fin:** si apruebas, el flujo termina y se muestran los resultados finales.
""")

try:
    png_bytes = graph.get_graph().draw_mermaid_png()
    st.image(png_bytes)
except Exception as e:
    st.warning("No se pudo renderizar el grafo automáticamente.")

def run_until_interrupt_or_end(initial_state: Optional[State] = None, resume_value: Optional[str] = None):
    """
    - Si initial_state está presente, arranca el grafo.
    - Si resume_value está presente, reanuda el interrupt.
    Devuelve el dict resultado. Si hay interrupt, vendrá en result["__interrupt__"].
    """
    if initial_state is not None:
        return graph.invoke(initial_state, config=config)

    # Reanudar
    return graph.invoke(Command(resume=resume_value), config=config)


# 1) Arranque
if start:
    if not product or not audience or not goal:
        st.warning("Rellena producto, público y objetivo.")
    else:
        result = run_until_interrupt_or_end(
            initial_state={"product": product, "audience": audience, "goal": goal}
        )
        st.session_state.last_result = result
        st.session_state.pending_interrupt = result.get("__interrupt__")
        st.rerun()


# 2) Si estamos interrumpidos, mostramos UI de elección
pending = st.session_state.pending_interrupt
result = st.session_state.last_result

if pending:
    # Según docs, __interrupt__ suele ser una lista de Interrupt(...) con value=payload :contentReference[oaicite:1]{index=1}
    interrupt_obj = pending[0]
    payload = getattr(interrupt_obj, "value", {}) or {}

    interrupt_type = payload.get("type")

    if interrupt_type == "choose_hook":
        st.subheader("🧠 Human-in-the-loop: elige el titular ganador")
        kws = payload.get("keywords_seen", [])
        ranked = payload.get("hooks_ranked", [])

        if kws:
            st.caption("Señales (keywords detectadas en la búsqueda):")
            st.write(", ".join(kws))

        if not ranked:
            st.error("No se generaron titulares para elegir. Reinicia e inténtalo otra vez.")
            st.stop()

        options = [x["hook"] for x in ranked]
        default_idx = 0

        selected = st.radio("Titulares (ordenados por score):", options, index=default_idx)
        edited = st.text_input("O edítalo (opcional):", value=selected)

        if st.button("✅ Reanudar grafo con este titular"):
            # Reanudamos el grafo: el valor pasado aquí será el return de interrupt() dentro del nodo HITL
            resumed = run_until_interrupt_or_end(resume_value=edited)

            st.session_state.last_result = resumed
            st.session_state.pending_interrupt = resumed.get("__interrupt__")  # debería ser None si terminó
            st.rerun()

    if interrupt_type == "review_copies":
        st.subheader("✅ Human-in-the-loop: aprueba o regenera las copies")
        copies = payload.get("copies", [])

        if copies:
            for c in copies:
                st.write("• ", c)

        colA, colB = st.columns(2)
        with colA:
            if st.button("✅ Aprobar y terminar"):
                resumed = run_until_interrupt_or_end(resume_value={"action": "approve"})
                st.session_state.last_result = resumed
                st.session_state.pending_interrupt = resumed.get("__interrupt__")  # debería ser None si terminó
                st.rerun()

        with colB:
            if st.button("🔁 Regenerar copies"):
                resumed = run_until_interrupt_or_end(resume_value={"action": "regenerate"})
                st.session_state.last_result = resumed
                st.session_state.pending_interrupt = resumed.get("__interrupt__")
                st.rerun()


# 3) Si no hay interrupt y tenemos resultado final, mostramos copies
if result and not pending:
    final_copies = result.get("final_copies")
    chosen_hook = result.get("chosen_hook")

    if chosen_hook:
        st.subheader("🏆 Titular final")
        st.write(chosen_hook)

    if final_copies:
        st.subheader("🚀 Copies finales")
        for c in final_copies:
            st.write("• ", c)
    else:
        st.info("No hay copies finales todavía. Pulsa ▶️ Empezar.")



