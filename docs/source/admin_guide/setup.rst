QCFractal Installation and Setup 
=====================================

.. admonition:: Note about PostgreSQL

  The QCFractal server uses `PostgreSQL <https://www.postgresql.org>`_ to store the data in a database.
  Depending on your use case, there are a few ways to setup postgres.

  For new users, the simplest way is to install PostgreSQL via conda, along with the QCFractal server packages.
  Then, you can let QCFractal handle creating and starting the database automatically.

  For advanced use cases, you are free to install and manage a PostgreSQL yourself, either on the same
  machine or on a different machine (where the QCFractal server will access it over the network).
  You may choose to do this for very large databases (100GB+) or if you have other requirements.

  These setup instructions will assume you want the simplest case, and we will let
  QCFractal manage the database.

Installation through conda
--------------------------

The QCFractal server can be installed via `conda/anaconda <https://www.anaconda.com>`_
or `mamba <https://github.com/mamba-org/mamba>`_. The packages exist under the
`QCArchive organization <https://anaconda.org/QCArchive>`_ on Anaconda.

.. tab-set::

  .. tab-item:: SHELL

    .. code-block:: bash

        mamba create -n qcf_server qcfractal postgresql -c conda-forge
        mamba activate qcf_server


Setting up the server
---------------------

You generally want to keep all files related to the QCFractal server in a single directory.
So we are going to create a directory, and then initialize a configuration file there.

.. tab-set::

  .. tab-item:: SHELL

    .. code-block:: bash

        mkdir qcf_server
        qcfractal-server --config=qcf_server/qcf_config.yaml init-config

This creates an example configuration file. You are now free to change those settings as
needed - see :ref:`server_configuration`.

Some fields are likely to be changed

  * **name** - A nice name for your server - is occasionally displayed for users
  * **logfile** - A file to log to. If not specified (or 'null'), will just log to the console.
  * **enable_security** - Set to **false** if you want to disable security (ie, users/passwords are not checked). Generally not recommended
  * **allow_unauthenticated_read** - Set to **false** if you want to require user login to view records, etc.
  * **database->database_name** - a descriptive name for the database (no spaces or special characters)
  * **database->database_port** - Port that the database runs on. **5432** is the default postgres port, so it may be in use already. Choose any that is not in use.
  * **api->host** - The server binds to this hostname. **127.0.0.1** will only allow access from the same computer. Change to **0.0.0.0** to allow access from anywhere (dangerous if you are not ready!)
  * **api->port** - Port that the web API runs on. **7777** should be ok for most cases, but you may change it

Now we are ready to initialize the database. This creates the database directory structure and files,
as well as the actual postgres database and tables for QCFractal.

.. tab-set::

  .. tab-item:: SHELL

    .. code-block:: bash

        qcfractal-server --config=qcf_server/qcf_config.yaml init-db


Before starting the server, it doesn't hurt to check the configuration to make sure it matches
your expectations.

.. tab-set::

  .. tab-item:: SHELL

    .. code-block:: bash

        qcfractal-server --config=qcf_server/qcf_config.yaml info


Now we may start the server! This will run the server in the foreground, so you can not use your terminal anymore.
You can place it in the background with **screen** or any other utilities if needed.

.. tab-set::

  .. tab-item:: SHELL

    .. code-block:: bash

        qcfractal-server --config=qcf_server/qcf_config.yaml start

To stop a running server, you can use **Ctrl-C**.


Next steps
---------------------

Next, you will probably want to set up an admin user (see :ref:`server_admin_users`)


.. _server_many_fast_calculations:

Running many fast calculations
------------------------------

With the default settings, the server can be the bottleneck for calculations that take milliseconds, such as those of
machine-learned potentials that are :ref:`run in batches <compute-manager-batching>`. Two changes help. They are not needed for
calculations that take seconds or longer.

**Accept more results per request.** By default, managers return 10 results at a time. In the server configuration, increase this to

.. code-block:: yaml

    api_limits:
      manager_tasks_return: 100

and restart the server. Managers use the new limit once they are restarted. Keep the default if results are large (for example,
if they contain wavefunctions), since each request is held in memory.

**Run more than one API process.** ``qcfractal-server start`` handles all requests in a single Python process. This limits the server
if several managers are returning results at the same time. It does not help with a single manager, which only sends one request
at a time. Start with one API process per busy GPU.

Additional API processes are started with ``start-api``. They use the same configuration file and database, but each needs a port
of its own:

.. code-block:: bash

    qcfractal-server --config=qcf_server/qcf_config.yaml start     # port 7777, and everything else the server does
    QCF_API__PORT=7778 qcfractal-server --config=qcf_server/qcf_config.yaml start-api
    QCF_API__PORT=7779 qcfractal-server --config=qcf_server/qcf_config.yaml start-api

Each command runs in the foreground. Start the first one before the others, since it may also start the database.

A load balancer then gives all of them a single address. Any will do. QCFractal does not include one. This is an example
for `nginx <https://nginx.org>`_, which has to be installed separately:

.. code-block:: nginx

    # Inside of the http { } block
    upstream qcfractal {
        least_conn;                       # pick the process with the fewest open requests
        server 127.0.0.1:7777;
        server 127.0.0.1:7778;
        server 127.0.0.1:7779;
        keepalive 32;
    }

    server {
        listen 127.0.0.1:8080;            # address for users and managers
        client_max_body_size 0;           # the default of 1 MB is too small for some requests

        location / {
            proxy_pass http://qcfractal;
            proxy_http_version 1.1;
            proxy_set_header Connection "";
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;      # for the access log of QCFractal
            proxy_read_timeout 300s;
        }

        # If an API process is down, close the connection rather than reporting an error (502).
        # Managers then keep their results and try again. Version 0.71 and older stop after a 502
        error_page 502 503 504 = @drop;
        location @drop { return 444; }
    }

Managers and users then connect to port 8080 instead of 7777. If that port can be reached from other computers, set up
`HTTPS <https://nginx.org/en/docs/http/configuring_https_servers.html>`_, since passwords are sent over this connection.
