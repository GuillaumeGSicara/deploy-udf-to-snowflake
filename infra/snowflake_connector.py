import os
import toml
from snowflake.snowpark import Session


def get_snowflake_connection_info(
    profile_name: str,
):
    snowflake_connections_path = os.path.expanduser("~/.snowflake/config.toml")

    with open(snowflake_connections_path) as file:
        connections = toml.load(file)
        if profile_name not in connections["connections"]:
            raise KeyError(f"Profile '{profile_name}' not found in configuration.")

        return connections["connections"][profile_name]


def get_connections_params(profile_name: str, session_params=None):
    conn_info = get_snowflake_connection_info(profile_name)
    return {
        "account": conn_info["account"],
        "user": conn_info["user"],
        "password": conn_info.get("password", ""),
        "authenticator": conn_info.get("authenticator", "externalbrowser"),
        "database": conn_info["database"],
        "schema": conn_info["schema"],
        "role": conn_info["role"],
        "warehouse": conn_info["warehouse"],
        "reuse_connection": conn_info.get("reuse_connection", "true"),
        "session_parameters": session_params if session_params else {},
    }


def get_local_snowpark_session(
    profile_name: str,
    session_params=None,
    snow_park_app_name: str = "local_developement_app",
) -> Session:
    connection_params = get_connections_params(profile_name, session_params)
    session: Session = (
        Session.builder.app_name(snow_park_app_name)
        .configs(connection_params)  # type: ignore
        .create()
    )

    return session
