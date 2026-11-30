FROM node:24-slim

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .

EXPOSE 3000

# The dev server on purpose: the app only runs locally, and Tilt's live update relies on
# Next.js hot reload. A deployment would need "next build" and "next start" instead.
CMD ["npm", "run", "dev"]
