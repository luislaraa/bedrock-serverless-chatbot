"""Load the demo stations into the Stations table of YOUR deployed stack.

Usage:
    python scripts/seed_stations.py --stack-name bicivento-chatbot [--region eu-west-1]

The table name is read from the CloudFormation stack outputs, so nothing
account-specific is hard-coded here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import boto3

SEED_FILE = Path(__file__).resolve().parent.parent / "data" / "seed" / "stations.json"


def stack_output(cfn, stack_name: str, key: str) -> str:
    outputs = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]["Outputs"]
    return next(o["OutputValue"] for o in outputs if o["OutputKey"] == key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stack-name", required=True)
    parser.add_argument("--region", default=None)
    args = parser.parse_args()

    session = boto3.Session(region_name=args.region)
    table_name = stack_output(session.client("cloudformation"), args.stack_name, "StationsTableName")
    table = session.resource("dynamodb").Table(table_name)
    stations = json.loads(SEED_FILE.read_text())
    with table.batch_writer() as batch:
        for station in stations:
            batch.put_item(Item=station)
    print(f"Seeded {len(stations)} stations into {table_name}")


if __name__ == "__main__":
    main()
