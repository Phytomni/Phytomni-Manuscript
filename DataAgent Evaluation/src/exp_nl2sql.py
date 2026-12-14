"""Run NL2SQL using existing rewrite workbooks; no LLM or prompts needed."""

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from nl2sql import NL2SQLAgent
from utils import get_token, run_stage, settings


def eval_nl2sql(data, nlsql_agent):
    sql_list = []
    query_data_list = []
    cell_value_list = []
    judge_res_list = []
    for qix, row in tqdm(data.iterrows(), total=len(data), desc="NL2SQL Eval"):
        sql, query_data = nlsql_agent.call_nl2sql(row["Rewrite_Result"], str(qix))
        sql_list.append(sql)
        query_data_list.append(query_data)
        ans_in_query_data = None
        if query_data == "NA":
            cell_value = "NA"
            ans_in_query_data = False
        else:
            if len(query_data) >= 2:
                cell_value = query_data[1][0]["cell_value"]
            else:
                cell_value = "NA"

        cell_value_list.append(cell_value)
        judge_res_list.append(ans_in_query_data)
    data["insight_sql"] = sql_list
    data["insight_answer"] = query_data_list
    data["ans_in_query_data"] = judge_res_list
    data["cell_value"] = cell_value_list
    return data


def evaluate(args):
    config = settings("IAM_URL", "IAM_USERNAME", "IAM_PASSWORD", "IAM_DOMAIN", "IAM_PROJECT",
                      "NL2SQL_URL", "WORKSPACE_ID", "SUBJECT_ID")
    if args.check_config:
        return
    mode = "with-rag" if args.with_rag else "no-rag"
    for version in ("Optimized", "Raw"):
        data = pd.read_excel(Path("../output/Sheet1") / version / f"MODEL-rewrite-{mode}.xlsx")
        agent = NL2SQLAgent(config, get_token(config))
        result = eval_nl2sql(data, agent)
        folder = Path("../result/Sheet1") / version
        folder.mkdir(parents=True, exist_ok=True)
        result.to_excel(folder / f"MODEL-{mode}-eval.xlsx", index=False)


def main(argv=None):
    return run_stage(argv, evaluate)


if __name__ == "__main__":
    raise SystemExit(main())
