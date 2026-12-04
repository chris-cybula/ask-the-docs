# Composers

A composer registers your services with Umbraco when the site starts. Umbraco finds every class that implements IComposer and calls its Compose method.

## Register many services

This composer registers a large set of services in one place. It is long on purpose: the block is bigger than one chunk.

```csharp
using Umbraco.Cms.Core.Composing;
using Umbraco.Cms.Core.DependencyInjection;

public class SiteComposer : IComposer
{
    public void Compose(IUmbracoBuilder builder)
    {
        builder.Services.AddSingleton<IArticleService, ArticleService>();
        builder.Services.AddSingleton<IAuthorService, AuthorService>();
        builder.Services.AddSingleton<IBannerService, BannerService>();
        builder.Services.AddSingleton<IBlogService, BlogService>();
        builder.Services.AddSingleton<ICalendarService, CalendarService>();
        builder.Services.AddSingleton<ICategoryService, CategoryService>();
        builder.Services.AddSingleton<ICommentService, CommentService>();
        builder.Services.AddSingleton<IContactService, ContactService>();
        builder.Services.AddSingleton<ICookieService, CookieService>();
        builder.Services.AddSingleton<IDownloadService, DownloadService>();
        builder.Services.AddSingleton<IEventService, EventService>();
        builder.Services.AddSingleton<IFaqService, FaqService>();
        builder.Services.AddSingleton<IFeedService, FeedService>();
        builder.Services.AddSingleton<IFooterService, FooterService>();
        builder.Services.AddSingleton<IFormService, FormService>();
        builder.Services.AddSingleton<IGalleryService, GalleryService>();
        builder.Services.AddSingleton<IHeaderService, HeaderService>();
        builder.Services.AddSingleton<IJobService, JobService>();
        builder.Services.AddSingleton<ILocationService, LocationService>();
        builder.Services.AddSingleton<IMenuService, MenuService>();
        builder.Services.AddSingleton<INewsService, NewsService>();
        builder.Services.AddSingleton<INewsletterService, NewsletterService>();
        builder.Services.AddSingleton<IOfficeService, OfficeService>();
        builder.Services.AddSingleton<IPartnerService, PartnerService>();
        builder.Services.AddSingleton<IPodcastService, PodcastService>();
        builder.Services.AddSingleton<IPollService, PollService>();
        builder.Services.AddSingleton<IProductService, ProductService>();
        builder.Services.AddSingleton<IProjectService, ProjectService>();
        builder.Services.AddSingleton<IQuoteService, QuoteService>();
        builder.Services.AddSingleton<IRatingService, RatingService>();
        builder.Services.AddSingleton<IRedirectService, RedirectService>();
        builder.Services.AddSingleton<IReviewService, ReviewService>();
        builder.Services.AddSingleton<ISearchService, SearchService>();
        builder.Services.AddSingleton<ISitemapService, SitemapService>();
        builder.Services.AddSingleton<ISliderService, SliderService>();
        builder.Services.AddSingleton<ITagService, TagService>();
        builder.Services.AddSingleton<ITeamService, TeamService>();
        builder.Services.AddSingleton<ITestimonialService, TestimonialService>();
        builder.Services.AddSingleton<IVideoService, VideoService>();
        builder.Services.AddSingleton<IWeatherService, WeatherService>();
    }
}
```

## Order

Composers run in an order Umbraco works out from their attributes. Use ComposeAfter when one composer needs another to run first.
