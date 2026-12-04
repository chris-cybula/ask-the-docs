---
description: >-
  How to install Umbraco
  with the .NET CLI.
---

# Install Umbraco

Installing Umbraco takes a few minutes with the .NET CLI and the Umbraco templates.

{% hint style="info" %}
Check the [requirements](requirements.md) before you start.
{% endhint %}

## Install the templates

Run this command once to get the Umbraco project templates.

```bash
dotnet new install Umbraco.Templates
```

## Create a project

{% include "../.gitbook/includes/course.md" %}

Create a new site with `dotnet new umbraco` and start it with `dotnet run`. The web installer opens in the browser and asks for a database and an admin login.

## Empty section
