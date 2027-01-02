*** Settings ***
Documentation       Catalog writes over HTTP and ``cicerone forget-user`` on
...                 local parquet input and output, no database.
Library             libraries/CiceroneSystemLibrary.py
Resource            resources/user_data.resource
Suite Setup         Seed And Train Dataset System

*** Test Cases ***
Forget User Erases Only That User
    Forget User Should Erase Only That User

Catalog Writes Are Readable
    Catalog Writes Should Be Readable

Catalog Deletes Remove Events
    Catalog Deletes Should Remove Events

Next Run Leaves Deleted Rows Out
    Next Run Should Leave Deleted Rows Out
