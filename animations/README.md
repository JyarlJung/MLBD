# Animations

Put your own `.vrma` and `.glb` animations here and reload the viewer: they appear in its list. A folder in here (one level) is a set of its own.

Two test motions come with MLBD: `acceleration-test.glb` moves the body up and down, `turn-test.glb` turns it left and right. Delete them if you do not need them.

The viewer finds the files through the folder list that `python -m http.server` shows. On a server without folder lists, such as GitHub Pages, only the files named in `list.json` appear; add yours there, or open one with the button.
