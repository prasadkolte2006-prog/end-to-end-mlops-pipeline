import sys
from typing import Optional


def error_message_detail(error: Exception, error_detail: Optional[object] = sys) -> str:
    """
    Create a detailed error message containing the script name,
    line number, and the original error message.
    """
    if error_detail is not None and hasattr(error_detail, "exc_info"):
        _, _, exc_tb = error_detail.exc_info()
    else:
        _, _, exc_tb = sys.exc_info()

    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        return (
            f"Error occurred in python script name [{file_name}] "
            f"line number [{line_number}] error message [{str(error)}]"
        )

    return f"Error: {str(error)}"


class CustomException(Exception):
    """
    Custom exception class that provides detailed traceback information.
    """

    def __init__(self, error_message: Exception, error_detail: Optional[object] = sys):
        super().__init__(str(error_message))
        self.error_message = error_message_detail(
            error=error_message,
            error_detail=error_detail
        )

    def __str__(self) -> str:
        return self.error_message