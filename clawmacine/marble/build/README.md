# Marble Roulette (embedded build)

The files in the parent folder are a build of [lazygyu/roulette](https://github.com/lazygyu/roulette)
(MIT, © 2022 LazyGyu, see `../LICENSE`) at commit `87298bf`, with a small entry file of our own in place of
the original page. Only the game engine is used: no ads, analytics, keyword sprites, community maps or recording.

To rebuild:

```
git clone https://github.com/lazygyu/roulette && cd roulette
cp <here>/embed.ts src/embed.ts
cp <here>/embed.page embed.html
npm install
npx parcel build embed.html --public-url ./ --dist-dir out --no-source-maps
# copy out/* to clawmacine/marble/ and rename embed.html to index.html
```
