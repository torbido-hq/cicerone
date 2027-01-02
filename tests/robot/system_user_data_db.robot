*** Settings ***
Documentation       Catalog writes over HTTP and ``cicerone forget-user`` on
...                 Postgres input and output. Requires a test DB URL (see CONTRIBUTING.md).
Library             libraries/CiceroneSystemLibrary.py
Resource            resources/user_data.resource
Suite Setup         Set Up Postgres System
Suite Teardown      Reset Postgres Schema

*** Test Cases ***
Forget User Erases Only That User
    Forget User Should Erase Only That User

Catalog Writes Are Readable
    Catalog Writes Should Be Readable

Catalog Deletes Remove Events
    Catalog Deletes Should Remove Events

Next Run Leaves Deleted Rows Out
    Next Run Should Leave Deleted Rows Out
