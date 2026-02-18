import os
#from databricks.sdk.runtime import spark
from pyspark.sql import DataFrame
from databricks.connect import DatabricksSession
from pyspark.sql import SparkSession
import mlflow


def get_spark():
    # Running inside Databricks (jobs/notebooks/serverless)
    if os.getenv("DATABRICKS_RUNTIME_VERSION"):
        return SparkSession.builder.getOrCreate()

    # Running locally (Cursor/VS Code) — use Databricks Connect
    try:
        from databricks.connect import DatabricksSession
        return DatabricksSession.builder.getOrCreate()
    except Exception:
        raise RuntimeError(
                "Databricks spark session creation failed "
            )