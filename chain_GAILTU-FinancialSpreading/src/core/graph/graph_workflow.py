
from langgraph.graph import END, START, StateGraph
from mlflow.models import set_model

from graph.graph_state import FinancialGraphState
from nodes.read_creditlens_template import read_creditlens_template
from nodes.annual_report_parser import annual_report_parser
from nodes.source_language import source_language
from nodes.connect_llm import connect_llm
from nodes.select_pages import select_pages_llm
from nodes.rag import rag_recovery
from nodes.confidence_refinement import confidence_refinement
from nodes.create_excel_output import create_excel_output


def build_graph():
    workflow = StateGraph(FinancialGraphState)

    workflow.add_node(
        "read_creditlens_template",
        read_creditlens_template,
    )
    workflow.add_node(
        "annual_report_parser",
        annual_report_parser,
    )
    workflow.add_node("source_language", source_language)
    workflow.add_node("connect_llm", connect_llm)
    workflow.add_node("select_pages_llm", select_pages_llm)
    workflow.add_node("rag_recovery", rag_recovery)
    workflow.add_node(
        "confidence_refinement",
        confidence_refinement,
    )
    workflow.add_node(
        "create_excel_output",
        create_excel_output,
    )

    workflow.add_edge(START, "read_creditlens_template")
    workflow.add_edge(
        "read_creditlens_template",
        "annual_report_parser",
    )
    workflow.add_edge(
        "annual_report_parser",
        "source_language",
    )
    workflow.add_edge("source_language", "connect_llm")
    workflow.add_edge("connect_llm", "select_pages_llm")
    workflow.add_edge("select_pages_llm", "rag_recovery")
    workflow.add_edge("rag_recovery", "confidence_refinement")
    workflow.add_edge(
        "confidence_refinement",
        "create_excel_output",
    )
    workflow.add_edge("create_excel_output", END)

    return workflow.compile()


set_model(build_graph())
