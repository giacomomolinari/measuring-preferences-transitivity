from utilities.utils import join_options


def test_join_options():
    option1 = "You receive a banana."
    option2 = "You receive a candy."

    joined = join_options(option1, option2)

    assert joined == "You receive a banana and you receive a candy."
