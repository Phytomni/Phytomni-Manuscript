import requests

from utils import post


class NL2SQLAgent:
    def __init__(self, config, token):
        self.config = config
        self.token = token

    def call_nl2sql(self, message_content: str, question_index: str):
        headers = {"X-Workspace-Id": self.config["WORKSPACE_ID"], "X-Auth-Token": self.token}
        body = {"message_content": message_content, "dialog_id": question_index,
                "subject_id": self.config["SUBJECT_ID"]}
        try:
            response = post(self.config["NL2SQL_URL"], body, self.config, headers)
            if response.status_code == 200:
                result = response.json()
                return result["sql_text"], result["query_data"]
        except (requests.RequestException, ValueError, KeyError, TypeError):
            pass
        return "Failure", "NA"
