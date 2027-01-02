*** Settings ***
Documentation       Catalog writes and erasing a user, the same on every backend.

*** Keywords ***
Forget User Should Erase Only That User
    [Documentation]    The CLI erases recommendations, track rows and history; the catalog user stays.
    Track Impressions And Click For User    u1
    Track Impressions And Click For User    u2
    Output Should Hold Rows For    u1
    ${report}=    Run Cicerone    forget-user    u1
    Should Match Regexp    ${report}    forgot u1: recommendations=[1-9]\\d* track=[1-9]\\d* exposures=0 history=[1-9]
    Output Should Hold No Rows For    u1
    Output Should Hold Rows For    u2
    ${body}=    Serve Request    GET    /recommendations/u1
    Should Be True    ${body}[fallback]
    Serve Should Return Recommendations For User    u2    ?exclude_consumed=false
    Serve Request    GET    /users/u1
    ${report}=    Run Cicerone    forget-user    u1
    Should Contain    ${report}    recommendations=0 track=0 exposures=0 history=0

Catalog Writes Should Be Readable
    [Documentation]    Users, items and events written over HTTP read back from the input store.
    Serve Request    PUT    /users/u-new    comment=vip
    ${body}=    Serve Request    GET    /users/u-new
    Should Be Equal    ${body}[row][comment]    vip
    Serve Request    PUT    /items/i-new    comment=fresh
    ${body}=    Serve Request    GET    /items/i-new
    Should Be Equal    ${body}[row][comment]    fresh
    Add Catalog Purchase    u-new    i-new
    Add Catalog Purchase    u-new    i2
    Catalog Events Should Be For Items    u-new    i-new    i2

Catalog Deletes Should Remove Events
    [Documentation]    Deleting an item or a user takes its events with it and leaves the others.
    Serve Request    DELETE    /items/i-new
    Serve Request    GET    /items/i-new    404
    Catalog Events Should Be For Items    u-new    i2
    Serve Request    DELETE    /users/u-new
    Serve Request    GET    /users/u-new    404
    Catalog Events Should Be For Items    u-new
    ${body}=    Serve Request    GET    /catalog/events/u2
    Should Not Be Empty    ${body}[events]

Next Run Should Leave Deleted Rows Out
    [Documentation]    After a retrain nothing is computed for a deleted user or from a deleted item.
    Serve Request    DELETE    /users/u2
    Serve Request    DELETE    /items/i1
    Run System Job Again    after-delete
    ${body}=    Serve Request    GET    /recommendations/u2
    Should Be True    ${body}[fallback]
    ${body}=    Serve Request    GET    /recommendations/u1
    Should Not Be True    ${body}[fallback]
    FOR    ${row}    IN    @{body}[items]
        Should Not Be Equal    ${row}[item_id]    i1
    END

Add Catalog Purchase
    [Arguments]    ${user_id}    ${item_id}
    ${event}=    Create Dictionary    user_id=${user_id}    item_id=${item_id}    event_type=purchase    occurred_at=2026-09-01T12:00:00Z
    ${events}=    Create List    ${event}
    ${body}=    Serve Request    POST    /catalog/events    events=${events}
    Should Be Equal As Integers    ${body}[accepted]    1

Catalog Events Should Be For Items
    [Arguments]    ${user_id}    @{item_ids}
    ${body}=    Serve Request    GET    /catalog/events/${user_id}
    ${found}=    Evaluate    sorted(event["item_id"] for event in $body["events"])
    Should Be Equal    ${found}    ${item_ids}
