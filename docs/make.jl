# The documentation site of MessagePassingRulesApproximations. Build it with `make docs`, or
# `julia --project=docs docs/make.jl`.
using Documenter, DocumenterInterLinks, DocInventories
using MessagePassingRulesApproximations
# Since 1.1 the code and its docstrings live in ExpectationApproximations, which this package
# re-exports, so the site documents that module too.
using ExpectationApproximations

# A registered package's site, by its published inventory. A first request to GitHub Pages can take
# seconds, longer than DocInventories' default timeout of one second, so it waits longer.
registered(name) = Inventory(
    "https://reactivebayes.github.io/$(name).jl/stable/objects.inv";
    root_url = "https://reactivebayes.github.io/$(name).jl/stable/", timeout = 30,
)

# The package depends on no other, and links to MessagePassingRulesBase's glossary only.
links = InterLinks(
    "MessagePassingRulesBase" => registered("MessagePassingRulesBase"),
)

for mod in (MessagePassingRulesApproximations, ExpectationApproximations.MPRACompat)
    DocMeta.setdocmeta!(mod, :DocTestSetup, :(using MessagePassingRulesApproximations); recursive = true)
end

makedocs(
    modules = [MessagePassingRulesApproximations, ExpectationApproximations.MPRACompat],
    sitename = "MessagePassingRulesApproximations.jl",
    # Every docstring appears on a page.
    checkdocs = :all,
    plugins = [links],
    pages = [
        "Overview" => "index.md",
        "Choosing a method" => "choosing.md",
        "Unscented transform" => "unscented.md",
        "Linearization" => "linearization.md",
        "Gauss–Hermite cubature" => "gauss-hermite.md",
        "Smoothing" => "smoothing.md",
    ],
    # Pages that show rule results as cards are larger than the defaults allow.
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        example_size_threshold = 400 * 1024, size_threshold_warn = 400 * 1024, size_threshold = 400 * 1024,
    ),
)

deploydocs(
    repo = "github.com/ReactiveBayes/MessagePassingRulesApproximations.jl.git",
    devbranch = "main",
    # A preview for every pull request but CompatHelper's, whose documentation nobody reviews;
    # `DocPreviewCleanup.yml` deletes it when the pull request closes.
    push_preview = !startswith(get(ENV, "GITHUB_HEAD_REF", ""), "compathelper/"),
)
