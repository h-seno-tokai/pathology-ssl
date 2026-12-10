from pathssl.data.core.table import format_table


def test_the_first_column_is_left_aligned_and_the_others_right_aligned():
    assert format_table(["name", "n"], [["a", 1], ["bcd", 22]]).splitlines() == [
        "name   n",
        "----  --",
        "a      1",
        "bcd   22",
    ]


def test_the_total_goes_below_a_second_rule_and_widens_the_columns():
    assert format_table(["name", "n"], [["a", 1]], total=["sum", 1000]).splitlines() == [
        "name     n",
        "----  ----",
        "a        1",
        "----  ----",
        "sum   1000",
    ]


def test_cells_are_written_with_str():
    assert format_table(["x", "y"], [[None, 2.5], [True, "ab"]]).splitlines() == [
        "x       y",
        "----  ---",
        "None  2.5",
        "True   ab",
    ]


def test_no_rows_leaves_the_header_and_the_rule():
    assert format_table(["x", "y"], []) == "x  y\n-  -"
