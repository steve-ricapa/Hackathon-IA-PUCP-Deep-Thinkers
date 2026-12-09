FROM node:22.14.0-bookworm AS build
WORKDIR /src
ARG VITE_CESIUM_ION_TOKEN=
ENV VITE_CESIUM_ION_TOKEN=$VITE_CESIUM_ION_TOKEN
ARG VITE_TERRAIN_URL=
ENV VITE_TERRAIN_URL=$VITE_TERRAIN_URL
COPY product/frontend/package.json product/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY product/frontend/ ./
RUN npm run build

FROM nginx:1.27.5-alpine
COPY product/frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /src/dist /usr/share/nginx/html
COPY --from=build /src/node_modules/cesium/Build/Cesium /usr/share/nginx/html/cesium
EXPOSE 80
