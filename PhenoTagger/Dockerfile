# FROM python:3.10

# ENV PYTHONDONTWRITEBYTECODE=1 \
#     PYTHONUNBUFFERED=1 \
#     PIP_NO_CACHE_DIR=1 \
#     NLTK_DATA=/app/nltk_data

# WORKDIR /app

# # First copy requirements to utilize cache
# COPY PhenoTagger/requirements.txt /app/PhenoTagger/requirements.txt
# RUN pip install --upgrade pip && pip install -r /app/PhenoTagger/requirements.txt

# # Now copy all the code
# COPY . /app/

# # Pre-download all used NLTK resources, no longer downloaded during runtime
# # You have listed these resources in your code: punkt, averaged_perceptron_tagger, wordnet, stopwords, words, maxent_ne_chunker, omw-1.4
# RUN python -m nltk.downloader -d /app/nltk_data \
#     punkt averaged_perceptron_tagger wordnet stopwords words maxent_ne_chunker omw-1.4 \
#  && ls -R /app/nltk_data

# #Start the script
# CMD ["python", "PhenoTagger/src/tagui.py"]

FROM python:3.10

# Install JRE (if there is Java dependency in batch tagging)
RUN apt-get update && apt-get install -y --no-install-recommends \
      openjdk-17-jre-headless \
  && rm -rf /var/lib/apt/lists/*

# Set JAVA_HOME (Debian/Ubuntu default path)
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="$JAVA_HOME/bin:$PATH"

# Python environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/app/nltk_data

# Working Directory
WORKDIR /app

# Copy requirements.txt first and install dependencies (using cache)
COPY PhenoTagger/requirements.txt /app/PhenoTagger/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/PhenoTagger/requirements.txt

# Copy the entire project
COPY . /app/

# Pre-download NLTK resources
RUN python -m nltk.downloader -d /app/nltk_data \
    punkt averaged_perceptron_tagger wordnet stopwords words maxent_ne_chunker omw-1.4 \
 && ls -R /app/nltk_data
# Default startup UI (can be overridden when docker run)
CMD ["python", "src/tagui.py"]

