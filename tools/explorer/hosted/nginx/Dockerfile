# Tenstorrent tt-explorer Nginx Dockerfile
# Nginx with the native ACME module

# The official image ships the ACME module (nginx-module-acme) and curl.
FROM nginx:1.31.11@sha256:b7045cf4e8f06ed868be035be6769cf74868104a44c0f137edb65385c9ebbae1

LABEL org.opencontainers.image.authors="it@tenstorrent.com"
LABEL maintainer="Tenstorrent IT <it@tenstorrent.com>"
LABEL description="Nginx with native ACME module support for tt-explorer"

# Copy main nginx configuration
COPY nginx.conf /etc/nginx/nginx.conf

# Copy custom nginx configuration template
COPY nginx.conf.template /etc/nginx/templates/default.conf.template

# Expose HTTP and HTTPS ports
EXPOSE 80/tcp 443/tcp

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost/ || exit 1

# Start Nginx in the foreground
CMD ["nginx", "-g", "daemon off;"]
