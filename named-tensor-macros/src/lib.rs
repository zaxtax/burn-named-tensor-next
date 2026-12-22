use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use syn::fold::Fold;
use syn::{
    BinOp, Expr, ExprConst, ExprRepeat, Ident, ImplItemConst, Item, ItemConst, ItemEnum,
    ItemStatic, TraitItemConst, Type, parse_macro_input,
};

/// Rewrite `+`, `-`, `*`, and `/` into the checked methods of the same name.
///
/// Applies to functions, methods, and inline modules. Const items, statics, and
/// array lengths keep the operator spelling, because operators are const and
/// method calls are not. Compound assignment such as `+=` is not rewritten and
/// keeps the runtime check.
#[proc_macro_attribute]
pub fn checked_ops(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let item = Ops.fold_item(parse_macro_input!(item as Item));
    TokenStream::from(quote!(#item))
}

struct Ops;

impl Fold for Ops {
    // Operators are const, method calls are not, so positions that must stay
    // const keep the operator spelling instead of being rewritten.
    fn fold_expr_const(&mut self, i: ExprConst) -> ExprConst {
        i
    }

    fn fold_item_const(&mut self, i: ItemConst) -> ItemConst {
        i
    }

    fn fold_item_static(&mut self, i: ItemStatic) -> ItemStatic {
        i
    }

    fn fold_impl_item_const(&mut self, i: ImplItemConst) -> ImplItemConst {
        i
    }

    fn fold_trait_item_const(&mut self, i: TraitItemConst) -> TraitItemConst {
        i
    }

    fn fold_expr_repeat(&mut self, i: ExprRepeat) -> ExprRepeat {
        i
    }

    fn fold_item_enum(&mut self, i: ItemEnum) -> ItemEnum {
        i
    }

    fn fold_type(&mut self, t: Type) -> Type {
        t
    }

    fn fold_expr(&mut self, e: Expr) -> Expr {
        let e = syn::fold::fold_expr(self, e);
        let Expr::Binary(b) = &e else { return e };
        let (tr, method) = match b.op {
            BinOp::Add(_) => ("Add", "add"),
            BinOp::Sub(_) => ("Sub", "sub"),
            BinOp::Mul(_) => ("Mul", "mul"),
            BinOp::Div(_) => ("Div", "div"),
            _ => return e,
        };
        let tr = Ident::new(tr, Span::call_site());
        let method = Ident::new(method, Span::call_site());
        let (lhs, rhs) = (&b.left, &b.right);
        // The trait import is what lets the same rewrite cover non-tensor
        // operands, whose owned `add` only exists through `Add`.
        syn::parse_quote! {
            {
                #[allow(unused_imports)]
                use ::core::ops::#tr as _;
                #lhs.#method(#rhs)
            }
        }
    }
}
