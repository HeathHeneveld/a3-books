# API Schemas

This document describes the shapes of the requests and responses for the two endpoints used in the initial A³ proof of concept.

## `/auction` endpoint

### Request

```
{
  "intent": "buy_book",
  "constraints": {
    "isbn"|"title"|"author": "string",
    "format": "string",      // one of "ebook", "audiobook", "hardcover", "paperback"
    "budget_max": number,      // optional maximum price the user is willing to pay
    "geo": "string"           // optional region code for the user
  }
}
```

### Response

```
{
  "sponsored_action": {
    "label": "Sponsored Action",
    "merchant_id": "string",      // identifier for the merchant providing the sponsored offer
    "quote": {
      "price": number,
      "format": "string",          // book format
      "availability": "string",    // e.g. "in stock", "backordered"
      "deeplink": "string"         // direct link to purchase/check out
    },
    "why": [ "string", ... ],      // rationale bullets for the recommendation
    "policy": {
      "disclosure": "sponsored",    // indicates the offer is sponsored
      "mute_brand_supported": true   // whether the user can mute the brand
    },
    "execute_token": "string"       // short‑lived token used to execute the purchase
  },
  "organic_alternatives": [
    {
      "merchant": "string",
      "deeplink": "string"
    },
    ...
  ]
}
```

## `/execute` endpoint

### Request

```
{
  "execute_token": "string",
  "user_inputs": {
    // optional user data passed along to the merchant at checkout (e.g. shipping address)
  }
}
```

### Response

```
{
  "action_id": "string",
  "state": "created"|"confirmed"|"failed",
  "deeplink": "string"  // optional deep link to the merchant's order confirmation
}
```