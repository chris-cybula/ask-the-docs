# Configuration

Umbraco reads its settings from appsettings.json when the site starts. Each section below changes one part of the site, and every change needs a restart before the backoffice shows it. Keep secrets out of the file and use user secrets or environment variables instead.

## Example

Set the site name under `Umbraco:CMS:Global` in appsettings.json and restart the site to see the new name in the backoffice. The same section holds the default culture, the timeout for backoffice logins and the folder that keeps temporary files while the site runs.

## Example

Turn on detailed errors in appsettings.Development.json while you build the site, and keep them off in production. The development file only loads when the environment is Development, so the production settings stay safe even when both files sit next to each other in the project.

## Connection strings

The database connection string lives under `ConnectionStrings:umbracoDbDSN`. SQLite works for a quick start on your own machine and SQL Server for production sites, where several web servers share one database and need a provider that handles many connections at the same time.
