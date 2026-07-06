from wsa.agent import get_agent


def test_factory_threads_view_into_the_executor():
    a = get_agent(object(), view=("009", 5))
    assert a._executor.view == ("009", 5)
