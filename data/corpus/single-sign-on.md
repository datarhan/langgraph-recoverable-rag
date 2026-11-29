# Single sign-on

Let your team sign in through your company identity provider.

## Availability

Single sign-on is available on the Business plan only. It works with any identity provider that supports SAML 2.0.

## Setup

An Owner pastes the identity provider metadata URL under Settings > Security > SSO and verifies the company email domain with a DNS record. Verification usually finishes within an hour.

## Enforcing SSO

Once SSO is enforced, password sign-in is switched off for every user on the verified domain. The Owner keeps a password as a break-glass login in case the identity provider is down.
