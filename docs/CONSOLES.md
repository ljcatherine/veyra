# Consoles

Where Veyra was run, by whom, and how far it got. One line for each firmware and kind of console.

| Firmware | Console | Homebrew | Veyra | Result | From |
| --- | --- | --- | --- | --- | --- |
| 14.40 | PS5 | FTP server and ELF loader, titles from `/data/homebrew` | 1.0.0 to 1.2.0 | Works; every number in these documents is from it | the maker |

**Is yours missing?** [Tell us how it went](https://github.com/ljcatherine/veyra/issues/new?template=console.yml), also when it
did not work. It takes the firmware, the loader, the model and its speed. Leave out keys and addresses.

What is known to depend on the console:

- Launchers made with an older SDK ended at once on 14.40. Veyra's are made with a current one; the next firmware may need
  a new build again.
- Speeds were measured with models on the console's own drive. A USB drive or an M.2 drive was not measured.
- A PS5 Pro was never tried. Its graphics chip is another one, and the driver knows only the PS5's.
