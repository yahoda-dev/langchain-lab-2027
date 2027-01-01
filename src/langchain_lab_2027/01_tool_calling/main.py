import json
from datetime import datetime
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from langchain_lab_2027.common import DEFAULT_MODEL


def main() -> None:
    llm = ChatOllama(model=DEFAULT_MODEL)
    llm_with_tools = llm.bind_tools([get_current_time])
    messages = [HumanMessage(content="지금 몇 시인지 24시간제로 알려줘.")]

    # 모델이 어떤 도구를 호출할지 판단한다.
    response = llm_with_tools.invoke(messages)
    print("도구 호출 요청:", response.tool_calls)

    if not response.tool_calls:
        # 현재 모델은 호출 요청을 content에 JSON 문자열로 담아 보낼 수 있다.
        try:
            request = json.loads(response.content)
        except (TypeError, json.JSONDecodeError):
            print("모델 응답:", response.content)
            return

        if request != {"name": get_current_time.name, "arguments": {}}:
            print("모델 응답:", response.content)
            return

        # 이 예제의 도구 요청임을 확인한 뒤 LangChain의 ToolCall 형식으로 옮긴다.
        # 호출 ID는 파이썬에서 만들어 이후 실행 결과와 요청을 연결할 때 쓴다.
        tool_call = ToolCall(
            name=request["name"],
            args=request["arguments"],
            id=str(uuid4()),
            type="tool_call",
        )
        print("텍스트에서 확인한 도구 호출 요청:", tool_call)
        response = AIMessage(content="", tool_calls=[tool_call])

    # 호출 요청 전체를 넘기면 도구가 호출 ID를 담은 ToolMessage를 반환한다.
    tool_messages = [get_current_time.invoke(call) for call in response.tool_calls]
    for tool_message in tool_messages:
        print("도구 실행 결과:", tool_message.content)

    # 사용자 질문, 모델의 호출 요청, 도구 실행 결과를 함께 전달한다.
    keep_time_format = SystemMessage(content="도구가 반환한 날짜와 시각을 형식 그대로 답변에 넣으세요.")
    final_response = llm.invoke([keep_time_format, *messages, response, *tool_messages])
    print("최종 답변:", final_response.content)


@tool
def get_current_time() -> str:
    """이 컴퓨터의 현재 날짜와 시각을 조회한다."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    main()
