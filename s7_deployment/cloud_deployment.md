![Logo](../figures/icons/functions.png){ align=right width="130"}
![Logo](../figures/icons/run.png){ align=right width="130"}

# Cloud deployment

---

!!! info "Core Module"

We are now returning to using the cloud. In [this module](../s6_the_cloud/using_the_cloud.md), you should have gone
through the steps of having your code in your GitHub repository to automatically build into a docker container, store
that, store data and pull it all together to make a training run. After the training is completed you should hopefully
have a file stored in the cloud with your trained model weights.

Today's exercises will be about serving those model weights to an end user. We focus on two different ways
of deploying our model: [Cloud Run functions](https://cloud.google.com/functions/docs) (formerly called Cloud Functions)
and [Cloud Run](https://cloud.google.com/run/docs). Both services are serverless, meaning that you do not have to
manage the server that runs your code.

<figure markdown>
![Image](figures/cloud_deployment_options.png){ width="1000" }
<figcaption>
GCP in general has 5 core deployment options. We are going to focus on Cloud Functions and Cloud Run, which are two
of the serverless options. In contrast to these two, you have the option to deploy to Kubernetes Engine and Compute
Engine which are more traditional ways of deploying your code. Here you have to manage the underlying infrastructure.
</figcaption>
</figure>

## Cloud Functions

Google Cloud Functions is the simplest way that we can deploy our code to the cloud. Note that the product has been
renamed to *Cloud Run functions* and, in the cloud console, functions are now created and managed from the
`Cloud Run` page. As stated above, it is a
serverless service, meaning that you do not have to worry about the underlying infrastructure. You just write your code
and deploy it. The service is great for small applications that can be encapsulated in **a single script**.

### ❔ Exercises

1. Go to the `Cloud Run` page in the cloud console (functions are now created from there). It can be found in the
    sidebar on the homepage or you can just search for it. Enable the services required for deploying functions or use
    the following command:

    ```bash
    gcloud services enable artifactregistry.googleapis.com cloudbuild.googleapis.com \
        run.googleapis.com logging.googleapis.com
    ```

2. Click the `Write a function` button which should take you to a screen like the image below. Give the service a name,
    set the server region to somewhere close by and change the authentication policy to `Allow public access` so we can
    access it directly from a browser. Remember to note down the URL of the function, shown next to `URL:` once it has
    been deployed, as we are going to use it later.

    <figure markdown>
    ![Image](figures/cloud_deployment_functions.png){ width="500" }
    </figure>

3. In the create form, for `Runtime` pick the newest `Python` option available (e.g. `Python 3.13`). After clicking
    `Create`, you should be taken to the `Source` tab of the function, which shows an inline editor with both a
    `main.py` and a `requirements.txt` file. Look over them and try to understand what they do. Be sure to take a
    look at the [functions-framework](https://github.com/GoogleCloudPlatform/functions-framework-python) which is a
    needed requirement of any Cloud Run function.

    <figure markdown>
    ![Image](figures/cloud_deployment_functions_code.png){ width="500" }
    </figure>

    After you have looked over the files, click the `Save and redeploy` button.

    ??? success "Solution"

        The `functions-framework` is a lightweight, open-source framework for turning Python functions into HTTP
        functions. Any function that you deploy to Cloud Run functions must use the framework, for example by
        wrapping it in the `@functions_framework.http` decorator.

4. Afterwards, the function should begin to deploy. When it is done, you should see ✅. Now let's test it by clicking
    the `Test` button.

    <figure markdown>
    ![Image](figures/cloud_deployment_test_function.png){ width="800" }
    </figure>

5. If you know what the application does, it should come as no surprise that it can run without any input. We
    therefore just send an empty request by clicking the `Test` button. Does the function return
    the output you expected? Wait for the logs to show up. What do they show?

    1. What should the test request payload look like in the testing prompt for the program to respond with

        ```txt
        Hallo General Kenobi!
        ```

        Try it out.

        ??? success "Solution"

            The default test request is a JSON object with a key `name` and a value. Therefore the request payload
            should look like this:

            ```json
            {
                "name": "General Kenobi"
            }
            ```

    2. Go to the function's service page and go to the URL for the application (shown next to `URL:`). Execute the
        API a couple of times. How can you change the URL to make the application respond with the same output as
        above?

        ??? success "Solution"

            You can change the URL to include a query parameter `name` with the value `General Kenobi`. For example

            ```txt
            https://function-3-abc123lz-uc.a.run.app?name=General%20Kenobi
            ```

            where you would need to replace everything before the `?` with your URL. Note that functions are served on
            the `a.run.app` domain, like any other Cloud Run service.

    3. Click on the metrics tab. You should hopefully see it being populated with a few data points. Identify what each
        panel is showing.

        ??? success "Solution"

            *  Request count: The number of requests per second that the service receives
            *  Request latencies: The time it takes for the service to handle a request
            *  Container memory utilization: The percentage of the allocated memory that instances use
            *  Container instance count: The number of container instances that are running the service

    4. Check out the logs tab. You should see that your application has already been invoked multiple times. Also, try
        to execute this command in a terminal:

        ```bash
        gcloud run services logs read <service-name>
        ```

6. Next, we are going to create our own application that takes some input so we can try to send it requests. We provide
    a very simple script to get started.

    !!! example "Simple script"

        ```python linenums="1" title="sklearn_cloud_functions.py"
        --8<-- "s7_deployment/exercise_files/sklearn_cloud_functions.py"
        ```

    1. Figure out what the script does and run the script. This should create a file with a trained model.

        ??? success "Solution"

            The file trains a simple KNN model on the iris dataset and saves it to a file called `model.pkl`.

    2. Next, create a storage bucket and upload the model file to the bucket. Try to do this using the
        `gcloud storage` command line tool and check afterward that the file is in the bucket.

        ??? success "Solution"

            ```bash
            gcloud storage buckets create gs://<bucket-name>  # creates the bucket
            gcloud storage cp model.pkl gs://<bucket-name>  # cp stands for copy
            ```

            where you replace `<bucket-name>` with the name of your bucket. Older tutorials often use the `gsutil`
            command line tool (e.g. `gsutil mb gs://<bucket-name>`), but it is being replaced by `gcloud storage`.

    3. Create a new function with the same initial settings as the first one, e.g. the same `Python` runtime and
        `Allow public access` authentication. Then
        implement in the `main.py` file code that:

        * Loads the model from the bucket
        * Takes a request with a list of integers as input
        * Returns the prediction of the model

        In addition to writing the `main.py` file, you also need to fill out the `requirements.txt` file. You need at
        least three packages to run the application. Remember to also change the `Function entry point` to the name of
        your function. If your deployment fails, try to go to the `Logs Explorer` page in `gcp` which can help you
        identify why.

        ??? success "Solution"

            The main script should look something like this:

            ```python linenums="1" title="main.py"
            --8<-- "s7_deployment/exercise_files/sklearn_main_function.py"
            ```

            And the requirement file should look like this:

            ```txt
            --8<-- "s7_deployment/exercise_files/sklearn_function_main_requirements.txt"
            ```

            Make sure that you are using the same version of `scikit-learn` as when you trained the
            model. Otherwise when trying to load the model you will most likely get an error.

    4. When you have successfully deployed the model, try to make predictions with it. What should the request
        look like?

        ??? success "Solution"

            It depends on how exactly you have chosen to implement `main.py`. But for the provided solution, the
            payload should look like this:

            ```json
            {
                "input_data": [1, 2, 3, 4]
            }
            ```

            with the corresponding `curl` command:

            ```bash
            curl -X POST \
                https://your-function-url/ \
                -H "Content-Type: application/json" \
                -d '{"input_data": [5.1, 3.5, 1.4, 0.2]}'
            ```

7. Let's try to figure out how to do the above deployment using `gcloud` instead of the console UI. The relevant command
    is [`gcloud run deploy`](https://cloud.google.com/sdk/gcloud/reference/run/deploy) used with the `--function` flag.
    For this command to work you will need to put the `main.py` and `requirements.txt` in a separate folder. Try to
    execute the command to successfully deploy the function.

    ??? success "Solution"

        ```bash
        gcloud run deploy <func-name> \
            --source <folder> --function knn_classifier --base-image python313 \
            --region <region> --allow-unauthenticated
        ```

        where you need to replace `<func-name>` with the name of your function, `<folder>` with the path to the
        folder containing the `main.py` and `requirements.txt` files and `<region>` with the region you want to
        deploy to. You can see the available runtime base images in
        [the Cloud Run documentation](https://cloud.google.com/run/docs/configuring/services/runtime-base-images).
        Note that older tutorials use `gcloud functions deploy <func-name> --gen2 --runtime python313
        --trigger-http --source <folder> --entry-point knn_classifier`, which is still supported for backwards
        compatibility with the Cloud Functions API.

8. (Optional) You can finally try to redo the exercises by deploying a PyTorch application. You will essentially
    need to go through the same steps as the sklearn example, including uploading a trained model to storage and
    writing a cloud function that loads it and returns some output. You are free to choose whatever PyTorch model you
    want.

## Cloud Run

Cloud Run functions are great for simple deployments that can be encapsulated in a single script with only simple
requirements. However, they do not scale with more advanced applications that may depend on multiple programming
languages. We are already familiar with how we can deal with this through containers, and
[Cloud Run](https://cloud.google.com/run/docs/overview/what-is-cloud-run) is the corresponding service in GCP for
deploying containers.

### ❔ Exercises

1. We are going to start locally by developing a small app that we can deploy. We provide two small examples to choose
    from: first is a small FastAPI app consisting of a single Python script and a docker file. The second is a small
    Streamlit app (which you can learn more about in [this module](frontend.md)) consisting of a single docker file.
    You can choose which one you want to work with.

    ??? example "Simple FastAPI app"

        ```python linenums="1" title="simple_fastapi_app.py"
        --8<-- "s7_deployment/exercise_files/simple_fastapi_app.py"
        ```

        ```dockerfile linenums="1" title="simple_fastapi_app.dockerfile"
        --8<-- "s7_deployment/exercise_files/simple_fastapi_app.dockerfile"
        ```

    ??? example "Simple Streamlit app"

        ```dockerfile linenums="1" title="streamlit_app.dockerfile"
        --8<-- "s7_deployment/exercise_files/streamlit_app.dockerfile"
        ```

    1. Start by going over the files belonging to your chosen app and understand what they do.

    2. Next, build the docker image belonging to the app.

        ```bash
        docker build -f <dockerfile> . -t gcp_test_app:latest
        ```

    3. Next tag and push the image to your artifact registry.

        ```bash
        docker tag gcp_test_app <region>-docker.pkg.dev/<project-id>/<registry-name>/gcp_test_app:latest
        docker push <region>-docker.pkg.dev/<project-id>/<registry-name>/gcp_test_app:latest
        ```

        Afterward, check that your artifact registry contains the pushed image.

2. Next, go to `Cloud Run` in the cloud console and enable the service or use the following command:

    ```bash
    gcloud services enable run.googleapis.com
    ```

3. Click the `Deploy container` button which should bring up the `Create service` form, similar to the one below.

    <figure markdown>
    ![Image](figures/cloud_deployment_run_create_service.png){ width="1000" }
    </figure>

    Do the following:

    * For *Deploy one revision from an existing container image*, click the select button, which will bring up all
        built containers, and pick the one you want to deploy. In the future, you probably want to choose the
        *Continuously deploy new revisions from a source repository* such that a new version is always deployed when
        a new container is built.

    * Hereafter, give the service a name and select the region. We recommend choosing a region close to you.

    * Set the authentication method to *Allow public access* such that we can call it without
        providing credentials. In the future, you may only set that authenticated invocations are allowed.

    * Expand the *Containers, Networking, Security* section and edit the port such that it matches the port your
        chosen application is listening on. If your docker file uses the `$PORT` environment variable you can set the
        port to anything.

    Finally, click the `Create` button and wait for the service to be deployed (may take some time).

    !!! warning "Common problems"

        If you get an error saying
        *The user-provided container failed to start and listen on the port defined by the PORT environment variable.*
        there are two common reasons for this:

        1. You need to make sure that your application listens on the port that Cloud Run sends traffic to (the
            `PORT` environment variable, 8080 by default). `EXPOSE` only documents the port; the important part is the
            `--port` argument in the `CMD`:

            ```dockerfile
            EXPOSE 8080
            CMD exec uvicorn main:app --port 8080 --host 0.0.0.0 --workers 1
            ```

            and make sure that your application is also listening on that port. If you hard code the port in your
            application (as in the above code) it is best to set it to 8080 which is the default port for cloud run.
            Alternatively, a better approach is to set it to the `$PORT` environment variable which is set by cloud run
            and can be accessed in your application:

            ```dockerfile
            EXPOSE 8080
            CMD exec uvicorn main:app --port $PORT --host 0.0.0.0 --workers 1
            ```

            Note that `EXPOSE` is evaluated when the image is built, where `$PORT` is not set yet, so we keep it at the
            default `8080`. It only documents the port, while the `CMD` reads `$PORT` when the container starts. Also
            note the `--host 0.0.0.0`, which makes the application listen on all network interfaces and not only on
            `localhost` inside the container.

            If you do this and then want to run locally you can run it as:

            ```bash
            docker run -p 8080:8080 -e PORT=8080 <image-name>:<image-tag>
            ```

        2. If you are serving a large machine-learning model, it may also be that your deployed container is running
            out of memory. You can try to increase the memory of the container by going to the *Edit container* and
            the *Resources* tab and increasing the memory.

4. If you manage to deploy the service you should see an image like this:

    <figure markdown>
    ![Image](figures/cloud_deployment_run_service_metrics.png){ width="1000" }
    </figure>

    You can now access your application by clicking the URL. This will access the root of your application, so you may
    need to add `/` or `/<path>` to the URL depending on how the app works.

5. Everything we just did in the console UI we can also do with
    [gcloud run deploy](https://cloud.google.com/sdk/gcloud/reference/run/deploy). How would you do that?

    ??? success "Solution"

        The command should look something like this

        ```bash
        gcloud run deploy <service-name> \
            --image <image-name>:<image-tag> --platform managed --region <region> --allow-unauthenticated
        ```

        where you need to replace `<service-name>` with the name of your service, `<image-name>` with the name of your
        image and `<region>` with the region you want to deploy to. The `--allow-unauthenticated` flag is optional but
        is needed if you want to access the service without providing credentials.

6. After deploying using the command line, make sure that the service is up and running by using these two commands:

    ```bash
    gcloud run services list
    gcloud run services describe <service-name> --region <region>
    ```

7. Instead of deploying our docker container using the UI or command line, which is a manual operation, we can do it
    continuously by using the `cloudbuild.yaml` file we learned about in the previous section. This is called
    [continuous deployment](https://resources.github.com/devops/fundamentals/ci-cd/deployment), and it is a way to
    automate the deployment process.

    <figure markdown>
    ![Image](../figures/continuous_x.png){ width="1000" }
    <figcaption>
    <a href="https://faun.pub/most-popular-ci-cd-pipelines-and-tools-ccfdce429867"> Image credit </a>
    </figcaption>
    </figure>

    Let's revise the `cloudbuild.yaml` file from the artifact registry exercises in
    [this module](../s6_the_cloud/using_the_cloud.md) which will build and push a specified docker image.

    !!! example "cloudbuild.yaml"

        ```yaml linenums="1" title="cloudbuild.yaml"
        steps:
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Build container image'
          args: [
            'build',
            '.',
            '-t',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/<image-name>',
            '-f',
            '<path-to-dockerfile>'
          ]
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Push container image'
          args: [
            'push',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/<image-name>'
          ]
        options:
          logging: CLOUD_LOGGING_ONLY
        ```

    Add a third step to the `cloudbuild.yaml` file that deploys the container image to Cloud Run. The relevant service
    you need to use is called `'gcr.io/cloud-builders/gcloud'` and the command is `'gcloud run deploy'`. Afterwards,
    reuse the trigger you created in the previous module or create a new one to build and deploy the container image
    continuously. Confirm that this works by making a change to your application and pushing it to GitHub and see if
    the application is updated continuously.

    ??? success "Solution"

        The full `cloudbuild.yaml` file should look like this:

        ```yaml
        steps:
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Build container image'
          args: [
            'build',
            '.',
            '-t',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/<image-name>',
            '-f',
            '<path-to-dockerfile>'
          ]
        - name: 'gcr.io/cloud-builders/docker'
          id: 'Push container image'
          args: [
            'push',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/<image-name>'
          ]
        - name: 'gcr.io/cloud-builders/gcloud'
          id: 'Deploy to Cloud Run'
          args: [
            'run',
            'deploy',
            '<service-name>',
            '--image',
            'europe-west1-docker.pkg.dev/$PROJECT_ID/<registry-name>/<image-name>',
            '--region',
            'europe-west1',
            '--platform',
            'managed',
            # optional argument if you want to inject secrets as environment variables
            '--update-secrets=<env-name-in-container>=<secret-name-in-secrets-manager>:latest'
          ]
        options:
          logging: CLOUD_LOGGING_ONLY
        ```

8. (Optional) A common pattern when using cloud run is that your application needs access to some storage during
    operations, either for reading or writing a file. This could be reading in a model checkpoint on startup and then
    writing some statistics during runtime. The easiest way to do this is to mount a storage bucket to your container.

    1. Consider the following application that reads and writes for a folder `FOLDER = "/gcs/<bucket-name>/"`.

        ??? example "Simple FastAPI app with storage"

            ```python linenums="1" title="simple_fastapi_app_volume.py"
            --8<-- "s7_deployment/exercise_files/simple_fastapi_app_volume.py"
            ```

        Replace the `<bucket-name>` in the folder path with a bucket you have created. Then write a small dockerfile
        and deploy the application to cloud run.

        ??? success "Solution"

            The dockerfile should look like this:

            ```dockerfile linenums="1" title="simple_fastapi_app_volume.dockerfile"
            --8<-- "s7_deployment/exercise_files/simple_fastapi_app_volume.dockerfile"
            ```

            and the deployment command should look like this:

            ```bash
            gcloud run deploy simple-fastapi-with-mounted-volume \
                --image <image-name>:<image-tag> --platform managed --region <region> --allow-unauthenticated
            ```

    2. If you then try to access either the `/upload/` or `/files/` endpoints you should see that the application at
        this point is unable to read or write to the folder location, because it is not mounted to the container yet.
        Mounting a volume can either be done through the command line or through the UI. You can read how to do this in
        the [cloud storage volume mounts guide](https://cloud.google.com/run/docs/configuring/services/cloud-storage-volume-mounts).
        Add a volume to your cloud run service and try to access the endpoints again making sure you can read and write.

        ??? success "Solution"

            If you are using the UI, follow the instructions in the link above. If you are using the command line, the
            command should look like this:

            ```bash
            gcloud run services update SERVICE \
                --add-volume name=<volume-name>,type=cloud-storage,bucket=<bucket-name> \
                --add-volume-mount volume=<volume-name>,mount-path="/gcs/<bucket-name>"
            ```

            The `<volume-name>` you can choose arbitrarily, but the `<bucket-name>` should be the name of the bucket
            you want to mount. And the `<mount-path>` should be the path you are reading from/writing to inside your
            application.

## 🧠 Knowledge check

1. In the previous module [on using the cloud](../s6_the_cloud/using_the_cloud.md) you learned about the Secrets
    Manager in GCP. How can you use this service in combination with Cloud Run?

    ??? success "Solution"

        In the cloud console, secrets can be set in the *Containers* tab under the
        *Variables and Secrets* section, see image below.

        <figure markdown>
        ![Image](figures/cloud_deployment_run_secrets.png){ width="500" }
        </figure>

        In the `gcloud` command, you can set the secret by using the `--update-secrets` flag.

        ```bash
        gcloud run deploy <service-name> \
            --image <image-name>:<image-tag> --platform managed \
            --region <region> --allow-unauthenticated \
            --update-secrets <env-var-name>=<secret-name>:<secret-version>
        ```

That ends the exercises on deployment. The exercises above are just a small taste of what deployment has to offer. In
both sections, we have explicitly chosen to work with *serverless* deployments. But what if you wanted to do the
opposite, i.e., being the one in charge of the management of the cluster that handles the deployed services? If you are
interested in taking deployment to the next level, you should get started on *Kubernetes* which is the de-facto
open-source container orchestration platform that is used in production environments. If you want to run ML workflows
on Kubernetes without managing a cluster yourself, a gentle start is
[Vertex AI Pipelines](https://cloud.google.com/vertex-ai/docs/pipelines/introduction), which runs Kubeflow Pipelines as
a managed service, and when you want full control of the infrastructure you can follow the GKE quickstart to
[create](https://cloud.google.com/kubernetes-engine/docs/quickstarts/create-cluster) your own Kubernetes cluster.
