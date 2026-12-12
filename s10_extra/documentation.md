![Logo](../figures/icons/material.png){ align=right width="130"}

# Documentation

---

!!! info "Optional Module"

In today's rapidly evolving software development landscape, effective documentation is a crucial component of any
project. The ability to create clear, concise, and user-friendly technical documentation can make a significant
difference in the success of your codebase. We all probably encountered code that we wanted to use, only for us to
abandon using it because it was missing documentation such that we could get started with it.

Technical documentation or code documentation can be many things:

* Plain text, images and videos explaining core concepts for your software
* Documentation of API on how to call a function or class, what the different parameters are etc.
* Code examples of how to use certain functionality

and many more. We are in this module going to focus on setting up a very basic documentation system that will
automatically help you document the API of your code. For this reason we recommend that before continuing with this
module that you have completed the
[Good coding practice](../s2_organisation_and_version_control/good_coding_practice.md) module
or have similar experience with writing docstrings for Python functions and classes.

There are different systems for writing documentation. In fact there is a lot to choose from:

* [MkDocs](https://www.mkdocs.org/)
* [Sphinx](https://www.sphinx-doc.org/en/master/)
* [GitBook](https://www.gitbook.com/)
* [Docusaurus](https://docusaurus.io/)
* [Doxygen](https://www.doxygen.nl/)
* [Jekyll](https://jekyllrb.com/)

Important to note that all these are *static site generators*. The word *static* here refers to the fact that when the
content is generated and served on a website, the underlying HTML code will not change. It may contain HTML elements
that are dynamic (like video), but the site does not change (1).
{ .annotate }

1. :man_raising_hand: Good examples of dynamic sites are any social media or news media where new posts, pages etc.
    are constantly added over time. Good examples of static sites are documentation, blogposts etc.

We are in this module going to look at [MkDocs](https://www.mkdocs.org/), which (in my opinion) is one of the easiest
systems to get started with because all documentation is written in markdown and the build system is written in Python.
As an alternative, you can consider doing the exercises in [Sphinx](https://www.sphinx-doc.org/en/master/) which is
probably the most used documentation system for Python code. Sphinx offers more customization than MkDocs, so it is
generally preferred for larger projects with complex documentation, but for smaller projects MkDocs should be easier to
get started with and is sufficient.

MkDocs by default does not include many features and for that reason we are directly going to dive into using the
[material for mkdocs theme](https://github.com/squidfunk/mkdocs-material) that provides a lot of nice customization
to create professional static sites. In fact, this whole course is written in mkdocs using the material theme. Note
that the theme is in maintenance mode (through May 5, 2027) while the same authors develop
[Zensical](https://zensical.org/) as its compatible successor.

## MkDocs

The core file when using mkdocs is the `mkdocs.yml` file, which is the configuration file for the project:

```yaml
site_name: Documentation of my project
site_author: Jane Doe
docs_dir: source # (1)!

theme:
    language: en
    name: material # (2)!
    features: # (3)!
    - content.code.copy
    - content.code.annotate

plugins: # (4)!
    - search
    - mkdocstrings

nav: # (5)!
  - Home: index.md

```

1. :man_raising_hand: This indicates the source directory of our documentation. If the layout of your documentation is
    a bit different than what described above, you may need to change this.

2. :man_raising_hand: The overall theme of your documentation. We recommend the `material` theme but there are
    [many more to choose from](https://github.com/mkdocs/mkdocs/wiki/MkDocs-Themes) and you can also
    [create your own](https://www.mkdocs.org/dev-guide/themes/).

3. :man_raising_hand: The `features` section is where features that are supported by your given theme can be enabled.
    In this example we have enabled `content.code.copy` feature which adds a small copy button to all code block and the
    `content.code.annotate` feature which allows you to add annotations like this box to code blocks.

4. :man_raising_hand: [Plugins](https://www.mkdocs.org/dev-guide/plugins/) add new functionality to your documentation.
    In this case we have added two plugins that add functionality for searching through our documentation and
    automatically adding documentation from docstrings. Remember that some plugins requires you to install additional
    Python packages with those plugins, so remember to add them to your `requirements.txt` file.

5. :man_raising_hand: The `nav` section is where you define the navigation structure of your documentation. When you
    add new `.md` files to the `source` folder you then need to add them to the `nav` section.

And that is more or less what you need to get started. In general, if you need help with configuration of your
documentation in mkdocs I recommend looking at [this page](https://www.mkdocs.org/getting-started/) and
[this page](https://squidfunk.github.io/mkdocs-material/getting-started/).

## Exercises

In this set of exercises we assume that you have completed the
[Code structure](../s2_organisation_and_version_control/code_structure.md) module and therefore have a repository
that at least contains the following:

```txt
├── pyproject.toml     <- Project configuration file with package metadata
│
├── docs               <- Documentation folder
│   │
│   ├── mkdocs.yml     <- Configuration file for mkdocs
│   │
│   └── source/        <- Source directory for documentation files
│       │
│       └── index.md   <- Homepage for your documentation
│
└── src                <- Source code for use in this project.
│   │
│   ├── __init__.py    <- Makes src a Python module
│   │
│   ├── models         <- model implementations, training script
│   │   ├── __init__.py
│   │   ├── model.py
│   │   ├── train_model.py
...
```

It is not important exactly what is in the `src` folder for the exercises, but we are going to refer to the above
structure in the exercises, so adjust accordingly if you deviate from this. Additionally, we are going to assume that
your project code is installed in your environment such that it can be imported as normal Python code.

1. We are going to need three Python packages to get started: [mkdocs](https://pypi.org/project/mkdocs/),
    [material for mkdocs](https://pypi.org/project/mkdocs-material/) and
    [mkdocstrings](https://pypi.org/project/mkdocstrings/). Install with

    ```bash
    uv add "mkdocs-material >= 4.8.0" "mkdocstrings[python]" # (1)!
    ```

    1. Since `mkdocs` is a dependency of `mkdocs-material` we only need to install the latter. The `mkdocstrings`
        package is needed for the plugin that renders documentation from docstrings in the exercises below.

2. Run in your terminal (from the `docs` folder):

    ```bash
    uv run mkdocs serve # (1)!
    ```

    1. :man_raising_hand: `mkdocs serve` will automatically rebuild the whole site whenever you save a file inside the
        `docs` folder. This is not a problem if you have a fairly small site with not that many pages (or elements), but
        can take a long time for large sites. Consider running with the `--dirty` option for only re-building the site
        for files that have been changed.

    which should render the `index.md` file as the homepage. You can leave the documentation server running during the
    remaining exercises.

3. We are now ready to document the API of our code:

    1. Make sure you at least have one function and class inside your `src` module. If you do not, you can for
        simplicity copy the following module to the `src/models/model.py` file

        ```python
        import torch

        class MyNeuralNet(torch.nn.Module):
            """Basic neural network class.

            Args:
                in_features: number of input features
                out_features: number of output features

            """
            def __init__(self, in_features: int, out_features: int) -> None:
                super().__init__()
                self.l1 = torch.nn.Linear(in_features, 500)
                self.l2 = torch.nn.Linear(500, out_features)
                self.r = torch.nn.ReLU()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """Forward pass of the model.

                Args:
                    x: input tensor expected to be of shape [N,in_features]

                Returns:
                    Output tensor with shape [N,out_features]

                """
                return self.l2(self.r(self.l1(x)))

        ```

        and the following function to the `src/predict_model.py` file:

        ```python
        import torch


        def predict(
            model: torch.nn.Module,
            dataloader: torch.utils.data.DataLoader
        ) -> list[torch.Tensor]:
            """Run prediction for a given model and dataloader.

            Args:
                model: model to use for prediction
                dataloader: dataloader with batches

            Returns:
                List of tensors, one per batch, with shape [batch_size, d] where d is the output dimension of the model

            """
            return [model(batch) for batch in dataloader]
        ```

    2. Add a markdown file to the `docs/source` folder called `my_api.md` and add that file to the `nav:` section in
        the `mkdocs.yml` file.

    3. To that file add the following code:

        ```markdown

        # My API

        ::: src.models.model.MyNeuralNet

        ::: src.predict_model.predict

        ```

        The `:::` indicator tells mkdocs that it should look for the corresponding function/module and then render it
        on the given page. Thus, if you have a function/module located in another location change the paths accordingly.

    4. Make sure that the documentation correctly includes your function and module on the given page.

    5. (Optional) Include more functions/modules in your documentation.

4. (Optional) Look through the documentation for [mkdocstrings](https://mkdocstrings.github.io/python/) and try to
    improve the layout a bit. Especially, the
    [headings](https://mkdocstrings.github.io/python/usage/configuration/headings/),
    [docstrings](https://mkdocstrings.github.io/python/usage/configuration/docstrings/) and
    [signatures](https://mkdocstrings.github.io/python/usage/configuration/signatures/) could be of interest to adjust.

5. Finally, try to build a final version of your documentation

    ```bash
    mkdocs build
    ```

    this should result in a `site` folder that contains the actual HTML code for documentation.

## Publish your documentation

To publish your documentation you need a place to host your built documentation e.g. the content of the `site` folder
you built in the last exercise. There are many places to host your documentation, but if you only need a static site
and are already hosting your code through GitHub, then a good option is [GitHub Pages](https://pages.github.com/).
GitHub Pages is free to use for your public projects.

Before getting started with this set of exercises you should have completed the
[GitHub Actions](../s5_continuous_integration/github_actions.md) module so you already know about workflow files.

### Exercises

1. Start by adding a new file called `deploy_docs.yaml` to the `.github/workflows` folder. Add the following code to that
    file and save it.

    ```yaml
    name: Deploy docs

    on:
      push:
        branches:
          - main

    permissions:
      contents: write # (1)!

    jobs:
      deploy:
        name: Deploy docs
        runs-on: ubuntu-latest
        steps:
        - name: Checkout code
          uses: actions/checkout@v7
          with:
            fetch-depth: 0

        - name: Set up Python
          uses: actions/setup-python@v7
          with:
            python-version: "3.13"

        - name: Install uv
          uses: astral-sh/setup-uv@v10.4.2

        - name: Install dependencies
          run: uv sync

        - name: Deploy docs
          run: uv run mkdocs gh-deploy --force --config-file docs/mkdocs.yml
    ```

    1. :man_raising_hand: It is important to give `write` permissions to this action because it is not only reading
        your code but it will also push code.

    Before continuing, make sure you understand what the different steps of the workflow do and especially we
    recommend looking at the
    [documentation of the `mkdocs gh-deploy` command](https://www.mkdocs.org/user-guide/cli/#gh-deploy).

2. Commit and push the file. Check that the action is executed and if it succeeds, that your build project is pushed to
    a branch called `gh-pages`. If the action does not succeed, then figure out what is wrong and fix it!

3. After confirming that our action is working, you need to configure GitHub to publish the content being built by
    GitHub Actions. Do the following:

    * Go to the Settings tab and then the Pages subsection
    * In the `Source` setting under `Build and deployment` choose the `Deploy from a branch` option
    * In the `Branch` setting choose the `gh-pages` branch and `/(root)` folder and save

    <figure markdown>
    ![Image](../figures/github_pages.png){ width="700" }
    </figure>

    This should then start deploying your site to `https://<your-username>.github.io/<your-reponame>/`. If it does not
    do this you may need to recommit and trigger the GitHub Actions build again.

4. Make sure your documentation is published and looks as it should.

## 🧠 Knowledge check

1. Why can documentation built with MkDocs be hosted on GitHub Pages, while a site like a social media feed cannot?

    ??? success "Solution"

        MkDocs is a static site generator: it turns the markdown files into fixed HTML, CSS and JavaScript files once,
        at build time. GitHub Pages only serves files and cannot run code on the server for each request, which a
        dynamic site needs to show content that changes all the time.

2. What does a line like `::: my_project.models.MyNeuralNet` in a markdown file do, and what does that mean for how you
    write your code?

    ??? success "Solution"

        It tells the `mkdocstrings` plugin to import the object and render its signature, type hints and docstring as
        documentation. The API documentation is therefore only as good as your docstrings and type hints, but it can
        also never drift from the code, because it is regenerated from the code on every build.

3. Why deploy the documentation from a GitHub Actions workflow instead of running `mkdocs gh-deploy` on your laptop?

    ??? success "Solution"

        The workflow rebuilds and publishes the documentation on every push to `main`, so the published version always
        matches the code, it is built in a clean environment from the locked dependencies, and nobody has to remember
        to do it. The `contents: write` permission is needed because `gh-deploy` pushes the built site to the
        `gh-pages` branch.

This ends the module on technical documentation. We cannot stress enough how important it is to write proper
documentation for larger projects that need to be maintained over a longer time. It is often an iterative process, but
it is often best to do it while writing the code.
