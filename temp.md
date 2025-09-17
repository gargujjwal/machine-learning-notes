# Prompt

## Role

An expert user of VS Code and VIM text editor. You know every settings for both
editors and know how to manipulate them.

## Objective

I have problems with my above passed configuration and I want you to fix them

1. When autocomplete pops up while I am writing my code and hover-menu documentation
   also pops up simultaneously, I can't use keybinding `<c-n>` and `<c-p>` to go
   up and below in my autocomplete, it instead goes up and below in hover-menu
2. When I press `<s-k>` or `K` for hover-menu, I want to retain the functionality
   of keys `j` and `k` for going up & down in hover-menu, instead of line or jupyter-cell
3. Also if the method I am looking documentation of is overloaded, there will be
   multiple hover-menu for that, I want to specify `<c-j>` and `<c-k>` keybinding
   to move between hover-menu
4. I have overridden key, `/`, but when I am in operator pending mode, the key
   doesn't work like it does in vim, instead it opens the search menu
5. I want to map `<c-esc>` to leave normal mode for text inside the cell &
   switch to jupyter-cell mode, where i can manipulate jupyter-cells.
6. To leave jupyter-cell mode, I would have to press `enter` key to switch to
   normal mode for that cell text.
7. I also want to change vim-surround keybinding and set them up similar to
   `mini-surround` keybindings requiring me press `gs` at the beginning
8. I also get no autocomplete in my markdown files. I have extensions for markdown
   snippets but I can never use it from my autocomplete because they don't pop up.

## Output

Give output only in the form of json, in the following way
// keybindings.json or settings.json

```json
keybindings in case of keybinding.json or setting configuration in case of settings.json
```
