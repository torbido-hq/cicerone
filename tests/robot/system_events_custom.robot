*** Settings ***
Documentation       A custom event source, registered from user code before the
...                 settings load, feeds serve like a built-in one. Local parquet
...                 input and output, no database.
Library             libraries/CiceroneSystemLibrary.py
Suite Setup         Train With A Custom Event Source
Suite Teardown      Stop Serve Events Runtime

*** Variables ***
${LIVE_USER}        u-live
${LIVE_ITEM}        i2

*** Test Cases ***
Purchase From A Custom Source Is Applied And Acked
    [Documentation]    Nothing is acked until the worker has written the rows.
    Start Serve With Events Runtime
    Dashboard Should Show No Incremental Flushes
    Queue Custom Source Purchase    ${LIVE_USER}    ${LIVE_ITEM}    custom-1
    Custom Source Should Have Acked Nothing
    Flush Events Worker Once
    Custom Source Should Have Acked After The Write    custom-1    ${LIVE_USER}    ${LIVE_ITEM}
    Serve Should Return Incremental Item    ${LIVE_USER}    ${LIVE_ITEM}    i3    i4
    Serve Should Hide Consumed Items    ${LIVE_USER}    ${LIVE_ITEM}    still_served=i1
    Dashboard Should Show Incremental Flush    1

*** Keywords ***
Train With A Custom Event Source
    Register Custom Event Source    robot-queue
    Seed And Train Dataset System    events_kind=robot-queue
