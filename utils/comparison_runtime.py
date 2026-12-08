import sys


def configure_utf8_streams(stdin=None, stdout=None, stderr=None):
    input_stream = sys.stdin if stdin is None else stdin
    output_streams = (
        sys.stdout if stdout is None else stdout,
        sys.stderr if stderr is None else stderr,
    )
    for stream in output_streams:
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")

    reconfigure_input = getattr(input_stream, "reconfigure", None)
    if callable(reconfigure_input):
        reconfigure_input(encoding="utf-8", errors="strict")
